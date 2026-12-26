"""Rebuild the archived trials from their pinned SIMD source, outside the checkout."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = 'f14345a0af596b4523389d379398680faf0245dc'
KEYS = ('simd', 's16', 's512', 's1024', 'warp', 'one')


def replace_block(src, start, end, replacement):
    i = src.index(start)
    j = src.index(end, i)
    return src[:i] + replacement + src[j:]


def generate(key):
    src = subprocess.check_output(
        ['git', 'show', BASE + ':validation/sinkhorn_ascendc.asc'], cwd=HERE, text=True)
    if key == 'simd':
        return src
    src = src.replace('#include "c_api/asc_simd.h"', '''#include "c_api/asc_simd.h"
#include "simt_api/asc_simt.h"
#include "simt_api/asc_fp8.h"''')
    if key == 'one':
        src = replace_block(src, '// Balance and writeback', '__simd_vf__ inline void clearVF',
                            (HERE / 'one.h').read_text() + '\n')
        src = replace_block(src, '// One element per valid row', '// Copy 16 G/M', '')
        src = replace_block(src, '            // 64 FP32 scratch', '        }',
                            '''            asc_vf_call<onePass<true>>(dim3(512), s->g, s->m, s->r, col, s->norm,
                                       col + D, s->w, s->result, count, step);
''')
        src = replace_block(src, '            balanceVF(', '            asc_sync_notify',
                            '''            asc_vf_call<onePass<false>>(dim3(512), row->g, row->m, batch->r + i, col,
                batch->norms + i, acc, (__ubuf__ F8*)work, (__ubuf__ F8*)work, length, 0.f);
''')
    else:
        threads = 512 if key == 'warp' else int(key[1:])
        header = (HERE / ('warp.h' if key == 'warp' else 'split.h')).read_text()
        src = replace_block(src, '// Balance and writeback', '__simd_vf__ inline void writebackVF',
                            header.replace('NTHREADS', str(threads)) + '\n')
        src = src.replace('            writebackVF(', f'''            asc_vf_call<rowPartials>(dim3({threads}), s->g, s->m, s->r, col, col + D + 128, count);
            writebackVF(''')
        src = src.replace('            balanceVF(', f'''            asc_vf_call<rowPartials>(dim3({threads}), row->g, row->m, batch->r + i, col, work + 128, length);
            balanceVF(''')
    src = src.replace('__ubuf__ Slot* slots = (__ubuf__ Slot*)0;', '''extern __ubuf__ float storage[];
    auto slots = (__ubuf__ Slot*)storage;''')
    src = src.replace('auto slots = (__ubuf__ RowSlot*)0;', '''extern __ubuf__ float storage[];
    auto slots = (__ubuf__ RowSlot*)storage;''')
    src = src.replace('sinkhorn<p><<<cores, nullptr, stream>>>', 'sinkhorn<p><<<cores, 80 * 1024, stream>>>')
    src = src.replace('balanceRows<<<cores, nullptr, stream>>>', 'balanceRows<<<cores, 128 * 1024, stream>>>')
    return src.replace('extern "C" int launch(', '''// Every slot lives inside the dynamic UB range, not in a second static allocation.
constexpr int MaxMixedUB = (256 - 8 - 32) * 1024;
constexpr int Scratch = (128 + Tile * 64) * sizeof(float);
static_assert(sizeof(Slot) * 2 + D * sizeof(float) + Scratch <= 80 * 1024);
static_assert(sizeof(RowSlot) * 4 + 2 * D * sizeof(float) + Scratch <= 128 * 1024);
static_assert(128 * 1024 <= MaxMixedUB && 80 * 1024 <= MaxMixedUB);

extern "C" int launch(''')


if __name__ == '__main__':
    dst = Path(sys.argv[1]).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    for key in KEYS:
        source = dst / (key + '.asc')
        source.write_text(generate(key))
        # Preserve explicit fused operations and the four-segment FP32 addition order.
        extra = [] if key == 'simd' else ['-ffp-contract=off']
        subprocess.run(['bisheng', '-O2', *extra, '-fPIC', '-std=c++20', '-mllvm',
                        '-cce-aicore-dcpreload-args=false', '--npu-arch=dav-3510', '-shared',
                        str(source), '-o', str(dst / (key + '.so')), '-lascendcl'], check=True)
