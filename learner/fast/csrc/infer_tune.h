// Tile configuration of the inference kernel's convolutions, autotuned on an A40 (batch 1, every shape fixed).
//   K0 3x3 64->64 @32        K1 3x3/2 64->128 @16       K2 3x3 128->128 @16 + 1x1/2 projection (64)
//   K3 3x3 128->128 @16      K4 3x3/2 128->256 @8       K5 3x3 256->256 @8 + projection (128)
//   K6 3x3 256->256 @8       K7 3x3/2 256->512 @4       K8 3x3 512->512 @4 + projection (256)
//   K9 3x3 512->512 @4
// Per kind: TH, TW (output pixel tile), COT (output channels per work item), KS (split of Cin), WM, WN, WK (warp grid).
#pragma once
#define CFG_K0 8,8,16,1,1,4,2
#define CFG_K1 8,8,32,4,1,4,2
#define CFG_K2 4,8,32,2,2,1,4
#define CFG_K3 4,4,32,1,2,2,2
#define CFG_K4 4,4,64,4,4,2,1
#define CFG_K5 8,8,64,16,1,8,1
#define CFG_K6 4,8,64,8,2,4,1
#define CFG_K7 4,4,128,16,4,2,1
#define CFG_K8 4,4,128,16,8,1,1
#define CFG_K9 4,4,128,16,4,2,1
#define STEM_PH 4
#define STEM_PW 4
#define HEAD_KCH 128
