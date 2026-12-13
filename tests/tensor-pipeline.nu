plugin use vulkan_matrix
use std/assert

def probabilities [rows: list<int>] {
    vulkan matrix permute [1 0 2]
    | vulkan matrix gather 0 $rows
    | vulkan matrix softmax --axis 2
}

def main [--device: string = 'd0'] {
    let path = ($env.TMPDIR? | default '/tmp' | path join $'probabilities-(random uuid).npy')
    let k = 3.0 | math ln
    let input = [[[0 $k] [0 0] [$k 0]] [[0 0] [$k 0] [0 $k]]]
    let select = {|rows| $input | vulkan matrix from-nu --device $device --dtype f32 | probabilities $rows }
    do $select [2 0] | vulkan matrix to-npy $path
    try {
        for share in [false true] {
            let scores = vulkan matrix from-npy $path --device $device --shared=$share
            assert equal $scores.shape [2 2 2]
            assert equal $scores.dtype f32
            let totals = $scores | vulkan matrix sum --axis 1 | vulkan matrix into-nu | flatten
            assert equal ($totals | length) 4
            for pair in ($totals | zip [1.0 1.0 0.75 1.25]) {
                assert (($pair.0 - $pair.1 | math abs) < 1e-5)
            }
        }
    } catch {|err|
        rm $path
        error make $err
    }
    rm $path
}
