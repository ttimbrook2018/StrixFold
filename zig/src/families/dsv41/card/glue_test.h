// What glue_test.zig compares glue.zig with: the card kernels' headers as a C compiler reads them.
#include "../../../../kernels/cuda/dsv41_card/dense.h"
#include "../../../../kernels/cuda/dsv41_card/mix_abi.h"
#include "../../../../kernels/cuda/dsv41_card/attn.h"
#include "../../../../kernels/cuda/dsv41_card/index_abi.h"
#include "../../../../kernels/cuda/dsv41_card/route.h"
#include "../../../../kernels/cuda/dsv41_card/link.h"
#include "../../../../kernels/cuda/dsv41_card/fill.h"
#include "../../../../kernels/cuda/dsv41_card/fill_link.h"
#include "../../../../kernels/cuda/dsv41_card/loop.h"

// sizes and offsets from the C compiler itself: glue_test.c defines the table, one row a field
typedef struct { const char* type; const char* field; unsigned long size, offset; } tf_ds_card_layout_row;
const tf_ds_card_layout_row* tf_ds_card_layout(unsigned long* rows);
