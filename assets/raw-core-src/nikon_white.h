#pragma once
// Same native code scale for the Bayer and dcraw paths. A 16-bit
// LinearRaw export no longer contains Nikon ADC codes.
static void calibrate_nikon(libraw_data_t& data) {
    if (data.idata.maker_index != LIBRAW_CAMERAMAKER_Nikon ||
        !data.rawdata.raw_image || !data.idata.filters) return;
    auto& c=data.rawdata.color;
    if (!c.maximum || c.maximum>16383) return;
    unsigned white=15892;
    if (c.maximum<=4095) white>>=2;
    else if (c.maximum<=8191) white>>=1;
    if (c.maximum<=2047) return;
    c.maximum=data.color.maximum=white;
    for (int k=0;k<4;++k) c.linear_max[k]=data.color.linear_max[k]=white;
    data.params.adjust_maximum_thr=0;
}
