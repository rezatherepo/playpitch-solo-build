// Minimal OpenH264 bridge. Input/output access units are length-prefixed Annex B.
// Raw frames use limited-range planar I420. No files, metadata or network access.
#include <wels/codec_api.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("invalid video or codec failure");
}
static void write_bytes(const void* p, size_t n) { check(fwrite(p,1,n,stdout)==n); }

static void decode(int width, int height, int frames) {
    ISVCDecoder *dec = nullptr;
    check(WelsCreateDecoder(&dec) == 0);
    SDecodingParam config{};
    config.eEcActiveIdc = ERROR_CON_DISABLE;
    config.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_AVC;
    check(dec->Initialize(&config) == 0);
    int count = 0;
    auto emit = [&](unsigned char** planes, SBufferInfo& info) {
        if (!info.iBufferStatus) return;
        auto& d = info.UsrData.sSystemBuffer;
        check(d.iWidth == width && d.iHeight == height && ++count <= frames);
        for (int i=0; i<3; ++i) {
            const int scale = i ? 2 : 1;
            for (int y=0; y<height/scale; ++y)
                write_bytes(planes[i]+y*d.iStride[i?1:0], width/scale);
        }
    };
    for (int i=0; i<frames; ++i) {
        uint32_t n;
        check(fread(&n,4,1,stdin)==1 && n>0 && n<=16777216);
        std::vector<unsigned char> buf(n+64);
        check(fread(buf.data(),1,n,stdin)==n);
        unsigned char *planes[3]{};
        SBufferInfo info{};
        check(dec->DecodeFrameNoDelay(buf.data(),n,planes,&info)==dsErrorFree);
        emit(planes,info);
    }
    int eos=1, pending=0;
    dec->SetOption(DECODER_OPTION_END_OF_STREAM,&eos);
    dec->GetOption(DECODER_OPTION_NUM_OF_FRAMES_REMAINING_IN_BUFFER,&pending);
    check(pending>=0 && pending<=frames);
    while (pending--) {
        unsigned char *planes[3]{};
        SBufferInfo info{};
        check(dec->FlushFrame(planes,&info)==dsErrorFree);
        emit(planes,info);
    }
    dec->Uninitialize();
    WelsDestroyDecoder(dec);
    check(count==frames);
}

static void encode(int width, int height, int frames) {
    ISVCEncoder *enc=nullptr;
    check(WelsCreateSVCEncoder(&enc)==0);
    SEncParamExt p{};
    check(enc->GetDefaultParams(&p)==0);
    p.iUsageType=CAMERA_VIDEO_REAL_TIME;
    p.iPicWidth=width; p.iPicHeight=height; p.fMaxFrameRate=24;
    p.iSpatialLayerNum=1; p.iTemporalLayerNum=1;
    p.iTargetBitrate=8000000;
    p.iRCMode=RC_OFF_MODE;  // consistent quality, no frame dropping
    p.bEnableFrameSkip=false; p.bEnableAdaptiveQuant=false;
    p.bEnableDenoise=false; p.uiIntraPeriod=48;
    p.iEntropyCodingModeFlag=1;
    p.eSpsPpsIdStrategy=CONSTANT_ID;
    p.iMultipleThreadIdc=1;
    p.iMinQp=12; p.iMaxQp=22;
    auto& layer=p.sSpatialLayers[0];
    layer.iVideoWidth=width; layer.iVideoHeight=height;
    layer.fFrameRate=24; layer.iSpatialBitrate=p.iTargetBitrate;
    layer.iDLayerQp=16; layer.uiProfileIdc=PRO_HIGH;
    layer.bVideoSignalTypePresent=true; layer.bFullRange=false;
    layer.bColorDescriptionPresent=true; layer.uiColorPrimaries=1;
    layer.uiTransferCharacteristics=13; layer.uiColorMatrix=1;
    check(enc->InitializeExt(&p)==0);
    const int size=width*height;
    std::vector<unsigned char> yuv(size*3/2);
    SSourcePicture pic{};
    pic.iPicWidth=width; pic.iPicHeight=height; pic.iColorFormat=videoFormatI420;
    pic.iStride[0]=width; pic.iStride[1]=pic.iStride[2]=width/2;
    pic.pData[0]=yuv.data(); pic.pData[1]=yuv.data()+size; pic.pData[2]=yuv.data()+size*5/4;
    for (int i=0; i<frames; ++i) {
        check(fread(yuv.data(),1,yuv.size(),stdin)==yuv.size());
        pic.uiTimeStamp=i*1000LL/24;
        SFrameBSInfo bs{};
        check(enc->EncodeFrame(&pic,&bs)==cmResultSuccess && bs.eFrameType!=videoFrameTypeSkip);
        for (int j=0; j<bs.iLayerNum; ++j) {
            const auto& l=bs.sLayerInfo[j];
            const auto* data=l.pBsBuf;
            for (int k=0; k<l.iNalCount; ++k) {
                int len=l.pNalLengthInByte[k];
                check(len>4 && !memcmp(data,"\0\0\0\1",4));
                uint32_t n=len-4;
                write_bytes(&n,4); write_bytes(data+4,n);
                data+=len;
            }
        }
        uint32_t end=0;
        write_bytes(&end,4);
    }
    enc->Uninitialize();
    WelsDestroySVCEncoder(enc);
}

int main(int argc,char** argv) {
    try {
        check(argc==5);
        int w=atoi(argv[2]), h=atoi(argv[3]), n=atoi(argv[4]);
        check(w>=32 && h>=32 && w<=1280 && h<=1920 && !(w%2 || h%2) && n>0 && n<=192);
        if (!strcmp(argv[1],"decode")) decode(w,h,n);
        else if (!strcmp(argv[1],"encode")) encode(w,h,n);
        else return 2;
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
