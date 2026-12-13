plugin use vulkan_matrix
use std/assert
use ../examples/layers.nu *

def check-layer [actual: any, expected: list] {
    let tolerance = if $actual.dtype == f32 { 2e-5 } else { 2e-11 }
    let got = $actual | vulkan matrix into-nu | flatten | flatten
    assert equal ($got | length) ($expected | length)
    for pair in ($got | zip $expected) {
        assert (($pair.0 - $pair.1 | math abs) < $tolerance) $'got ($pair.0), expected ($pair.1)'
    }
}

def main [--device: string = 'd0'] {
    for dtype in [f32 f64] {
        let upload = {|data| $data | vulkan matrix from-nu --device $device --dtype $dtype }
        let x = do $upload [[1 2] [3 4]]
        let weight = do $upload [2 -1]
        let a = 2.50001 | math sqrt
        let b = 12.50001 | math sqrt
        let normalized = [[(2 / $a) (-2 / $a)] [(6 / $b) (-4 / $b)]]
        check-layer ($x | rmsnorm $weight) ($normalized | flatten)

        let angles = rotations 0 2 4 --device $device --dtype $dtype
        let vectors = do $upload [[[1 2 3 4]] [[1 0 0 1]]]
        let spun = $vectors | rope $angles
        assert equal $spun.shape [2 1 4]
        check-layer $spun [1 2 3 4 (1 | math cos) (1 | math sin) (-0.01 | math sin) (0.01 | math cos)]
        let last = rotations 1 1 4 --device $device --dtype $dtype
        let tail = $vectors | vulkan matrix slice 0 1 2 | rope $last
        check-layer $tail [(1 | math cos) (1 | math sin) (-0.01 | math sin) (0.01 | math cos)]
        assert error { rotations 0 2 3 --device $device --dtype $dtype }

        # Two queries per KV head. Position zero sees two keys, the next sees three.
        # The scaled logits are either [0 ln(3) 0] or all zero.
        let r = 2.0 | math sqrt
        let l = 3.0 | math ln
        let row = [[$l 0] [0 $l] [0 $l] [$l 0]]
        let q = do $upload [$row $row]
        let k = do $upload [[[0 0] [0 0]] [[$r 0] [0 $r]] [[0 0] [0 0]]]
        let v = do $upload [[[0 0] [10 -10]] [[2 -2] [12 -12]] [[8 -8] [18 -18]]]
        let first = [1.5 -1.5 1 -1 11.5 -11.5 11 -11]
        let second = [2.8 -2.8 (10 / 3) (-10 / 3) 12.8 -12.8 (40 / 3) (-40 / 3)]
        let context = $q | attention $k $v
        assert equal $context.shape [2 8]
        check-layer $context [...$first ...$second]
        check-layer ($q | vulkan matrix slice 0 1 2 | attention $k $v) $second
        assert error { $q | attention ($k | vulkan matrix slice 0 0 1) $v }
        assert error { $q | vulkan matrix slice 1 0 3 | attention $k $v }

        let w1 = do $upload [[1 0] [0 1] [1 -1]]
        let w2 = do $upload [[1 0 1] [0 1 -1]]
        let w3 = do $upload [[0 1] [1 0] [1 1]]
        let silu = {|n| $n / (1.0 + ((0.0 - $n) | math exp)) }
        let expected = {|rows|
            $rows | each {|xy|
                let z = (do $silu ($xy.0 - $xy.1)) * ($xy.0 + $xy.1)
                [((do $silu $xy.0) * $xy.1 + $z) ((do $silu $xy.1) * $xy.0 - $z)]
            } | flatten
        }
        check-layer ($x | ffn $w1 $w2 $w3) (do $expected [[1 2] [3 4]])
        check-layer ($x | rmsnorm $weight | ffn $w1 $w2 $w3) (do $expected $normalized)
    }
}
