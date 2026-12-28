"""Narrow ISO BMFF adapter for trusted, single-track Comfy AVC renders.
Reject layouts we do not understand. No input boxes, tags, SEI or SPS are copied.
"""
from pathlib import Path
import struct
import subprocess

import numpy as np


def require(condition, message="unsupported MP4"):
    if not condition:
        raise ValueError(message)


def boxes(blob):
    offset = 0
    while offset < len(blob):
        size, name = struct.unpack_from(">I4s", blob, offset)
        require(8 <= size <= len(blob) - offset, "invalid box size")
        yield name, blob[offset + 8:offset + size]
        offset += size


def child(blob, *keys):
    for key in keys:
        matches = [v for k, v in boxes(blob) if k == key]
        require(len(matches) == 1, "expected exactly one " + key.decode())
        blob = matches[0]
    return blob


def uint(buf, i=0):
    return struct.unpack_from(">I", buf, i)[0]


def units(blob, expected_fps):
    require(0 < len(blob) <= 64 << 20)
    root = memoryview(blob)
    mdia = child(root, b"moov", b"trak", b"mdia")
    require(bytes(child(mdia, b"hdlr")[8:12]) == b"vide")
    mdhd = child(mdia, b"mdhd")
    require(mdhd[0] == 0)
    table = child(mdia, b"minf", b"stbl")
    stts = child(table, b"stts")
    require(uint(stts, 4) == 1 and uint(stts, 12) * expected_fps == uint(mdhd, 12),
            "not the expected constant frame rate")
    n = uint(stts, 8)
    require(n in ((81, 129) if expected_fps == 16 else (120, 192)), "unsupported length")
    require(uint(mdhd, 16) == n * uint(stts, 12))
    for name, body in boxes(table):
        if name == b"ctts":
            require(body[0] == 0 and uint(body, 4) <= n)
            pts = []
            for count, delay in struct.iter_unpack(">II", body[8:]):
                require(len(pts) + count <= n)
                for _ in range(count):
                    pts.append(len(pts) * uint(stts, 12) + delay)
            require(len(pts) == n and np.all(np.diff(sorted(pts)) == uint(stts, 12)), "uneven PTS")
    avc = child(child(table, b"stsd")[8:], b"avc1")
    w, h = struct.unpack_from(">HH", avc, 24)
    require((w, h) in ([(480, 848), (576, 1024), (720, 1280)] if expected_fps == 16 else [(720, 1280)]))
    require(bytes(child(avc[78:], b"colr")) == COLOR, "expected BT.709 matrix, sRGB transfer, limited range")
    cfg = child(avc[78:], b"avcC")
    require(cfg[0] == 1 and (cfg[4] & 3) == 3)
    header = bytearray()
    j = 5
    for mask in (31, 255):
        count = cfg[j] & mask
        j += 1
        for _ in range(count):
            length = int.from_bytes(cfg[j:j+2], "big")
            j += 2
            require(0 < length <= len(cfg)-j)
            header.extend(b"\0\0\0\1")
            header.extend(cfg[j:j+length])
            j += length
    stsz = child(table, b"stsz")
    require(uint(stsz, 4) == 0 and uint(stsz, 8) == n and len(stsz) == 12 + 4*n)
    stco = child(table, b"stco")
    chunks = uint(stco, 4)
    require(1 <= chunks <= n)
    stsc = child(table, b"stsc")
    layout = list(struct.iter_unpack(">III", stsc[8:]))
    require(layout and layout[0][0] == 1 and len(layout) == uint(stsc, 4))
    sample = 0
    result = bytearray()
    group = 0
    for chunk in range(1, chunks+1):
        if group+1 < len(layout) and chunk == layout[group+1][0]:
            group += 1
        offset = uint(stco, 4+chunk*4)
        count, desc = layout[group][1:]
        require(desc == 1 and 0 < count <= n-sample)
        for _ in range(count):
            end = offset + uint(stsz, 12+sample*4)
            require(offset < end <= len(root))
            unit = bytearray() if sample else header.copy()
            while offset < end:
                length = uint(root, offset)
                offset += 4
                require(0 < length <= end-offset)
                unit.extend(b"\0\0\0\1")
                unit.extend(root[offset:offset+length])
                offset += length
            result.extend(struct.pack("<I", len(unit)))
            result.extend(unit)
            sample += 1
    require(sample == n)
    return w, h, n, result


def bridge(mode, data, width, height, n):
    exe = Path(__file__).with_name("pp-avc")
    return subprocess.run([str(exe), mode, str(width), str(height), str(n)], input=data,
                          capture_output=True, timeout=90, check=True).stdout


def decode(blob, fps):
    w, h, count, stream = units(blob, fps)
    yuv = bridge("decode", stream, w, h, count)
    return np.frombuffer(yuv, np.uint8).reshape(count, h * 3 // 2, w)


def u32(*xs):
    return struct.pack(">" + "I"*len(xs), *xs)


def u16(*xs):
    return struct.pack(">" + "H"*len(xs), *xs)


def box(tag, payload):
    return u32(8+len(payload)) + tag + payload


COLOR = b"nclx" + u16(1, 13, 1) + b"\0"
MATRIX = u32(65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)


def encode(yuv):
    n = len(yuv)
    require(n in (120, 192) and yuv.shape == (n, 1920, 720) and yuv.dtype == np.uint8)
    # subprocess.communicate counts slices in elements. A multidimensional
    # memoryview would send just the first pipe buffer and stall the encoder.
    stream = bridge("encode", memoryview(yuv).cast("B"), 720, 1280, n)
    sps = pps = None
    samples, keys = [], []
    cursor = 0
    for i in range(n):
        frame = bytearray()
        key = False
        while True:
            size = struct.unpack_from("<I", stream, cursor)[0]
            cursor += 4
            if not size:
                break
            nal = stream[cursor:cursor+size]
            require(len(nal) == size)
            cursor += size
            kind = nal[0] & 31
            if kind == 7:
                require(sps is None or sps == nal, "SPS changed")
                sps = nal
            elif kind == 8:
                require(pps is None or pps == nal, "PPS changed")
                pps = nal
            elif kind in (1, 5):
                frame.extend(u32(size)+nal)
                key |= kind == 5
        require(frame, "encoder dropped frame")
        samples.append(frame)
        if key:
            keys.append(i+1)
    require(cursor == len(stream) and sps and pps and keys and keys[0] == 1)
    return mux(samples, keys, sps, pps)


def mux(samples, keys, sps, pps):
    # Exactly one AVC track. CFR, no edit lists, no UUID, udta, metadata or SEI.
    n = len(samples)
    duration = n*1000
    ftyp = box(b"ftyp", b"isom"+u32(512)+b"isomiso2avc1mp41")
    times = u32(0, 0, 0, 24000, duration)
    mvhd = box(b"mvhd", times+u32(65536)+u16(256)+bytes(10)+MATRIX+bytes(24)+u32(2))
    tkhd = box(b"tkhd", u32(7, 0, 0, 1, 0, duration)+bytes(16)+MATRIX+u32(720 << 16, 1280 << 16))
    mdhd = box(b"mdhd", times+u16(0x55c4, 0))
    hdlr = box(b"hdlr", bytes(8)+b"vide"+bytes(13))
    vmhd = box(b"vmhd", u32(1)+bytes(8))
    dinf = box(b"dinf", box(b"dref", u32(0, 1)+box(b"url ", u32(1))))
    config = b"\1"+sps[1:4]+b"\xff\xe1"+u16(len(sps))+sps+b"\1"+u16(len(pps))+pps
    if sps[1] == 100:
        config += b"\xfd\xf8\xf8\0"
    visual = (bytes(6)+u16(1)+bytes(16)+u16(720, 1280)+u32(72<<16, 72<<16, 0)
              +u16(1)+bytes(32)+u16(24, 65535))
    avc1 = box(b"avc1", visual+box(b"avcC", config)+box(b"colr", COLOR)+box(b"pasp", u32(1, 1)))
    tables = (box(b"stsd", u32(0, 1)+avc1)+box(b"stts", u32(0, 1, n, 1000))
              +box(b"stss", u32(0, len(keys), *keys))+box(b"stsc", u32(0, 1, 1, n, 1))
              +box(b"stsz", u32(0, 0, n, *map(len, samples))))

    def movie(offset):
        stbl = box(b"stbl", tables+box(b"stco", u32(0, 1, offset)))
        mdia = box(b"mdia", mdhd+hdlr+box(b"minf", vmhd+dinf+stbl))
        return box(b"moov", mvhd+box(b"trak", tkhd+mdia))

    return ftyp+movie(len(ftyp)+len(movie(0))+8)+box(b"mdat", b"".join(samples))
