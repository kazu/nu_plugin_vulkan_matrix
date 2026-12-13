plugin use vulkan_matrix
use std/assert

def check-values [actual: any, expected: list, dtype: string, device: string] {
    assert equal $actual.dtype $dtype
    assert equal $actual.device $device
    let values = $actual | vulkan matrix into-nu | flatten
    assert equal ($values | length) ($expected | length)
    let tolerance = if $dtype == f32 { 3e-6 } else { 2e-12 }
    for pair in ($values | zip $expected) {
        let want = $pair.1
        if ($want | into string) in ['NaN' 'inf' '-inf'] {
            assert equal ($pair.0 | into string) ($want | into string)
        } else {
            let bound = $tolerance * (1.0 + ($want | math abs))
            assert (($pair.0 - $want | math abs) <= $bound) $'($dtype): got ($pair.0), expected ($want)'
        }
    }
}

def main [--device: string = 'd0'] {
    for dtype in [f32 f64] {
        let data = [-5.0 -1.0 0.0 0.25 1.0 4.0]
        let x = $data | vulkan matrix from-nu --device $device --dtype $dtype
        check-values ($x | vulkan matrix exp) ($data | each { math exp }) $dtype $device
        check-values ($x | vulkan matrix sqrt) [NaN NaN 0.0 0.5 1.0 2.0] $dtype $device
        check-values ($x | vulkan matrix rsqrt) [NaN NaN inf 2.0 1.0 0.5] $dtype $device
        let extremes = [-inf -1e20 1e20 inf NaN] | vulkan matrix from-nu --device $device --dtype $dtype
        check-values ($extremes | vulkan matrix sqrt) [NaN NaN 1e10 inf NaN] $dtype $device
        check-values ($extremes | vulkan matrix rsqrt) [NaN NaN 1e-10 0.0 NaN] $dtype $device
        check-values ($extremes | vulkan matrix exp) [0.0 0.0 inf inf NaN] $dtype $device
        check-values ($extremes | vulkan matrix silu) [0.0 0.0 1e20 inf NaN] $dtype $device
        check-values ($extremes | vulkan matrix gelu) [0.0 0.0 1e20 inf NaN] $dtype $device
        if $dtype == f64 {
            let large = [700.0 709.0] | vulkan matrix from-nu --device $device --dtype $dtype
            check-values ($large | vulkan matrix exp) ([700.0 709.0] | each { math exp }) $dtype $device
        }

        let silu = $data | each {|v| $v / (1.0 + ((0.0 - $v) | math exp)) }
        let gelu = $data | each {|v|
            let t = 0.7978845608028654 * ($v + 0.044715 * $v ** 3)
            0.5 * $v * (1.0 + ($t | math tanh))
        }
        check-values ($x | vulkan matrix silu) $silu $dtype $device
        check-values ($x | vulkan matrix gelu) $gelu $dtype $device

        let scores = ([[1000 1001 999] [-1000 -1000 -1000] [1 NaN 2]]
            | vulkan matrix from-nu --device $device --dtype $dtype)
        let weights = [0.0 1.0 -1.0] | each { math exp }
        let total = $weights | math sum
        let row = $weights | each {|w| $w / $total }
        let third = 1.0 / 3.0
        let probs = $scores | vulkan matrix softmax
        check-values $probs [...$row $third $third $third NaN NaN NaN] $dtype $device
        let cols = $scores | vulkan matrix transpose | vulkan matrix softmax --axis 0
        check-values $cols [$row.0 $third NaN $row.1 $third NaN $row.2 $third NaN] $dtype $device
        let sums = $x | vulkan matrix silu | vulkan matrix softmax | vulkan matrix sum --axis 0
        assert (((($sums | vulkan matrix into-nu) - 1.0) | math abs) < 1e-6)

        let empty = [] | vulkan matrix from-nu --device $device --dtype $dtype --shape [2 0]
        assert equal ($empty | vulkan matrix softmax --axis 0).shape [2 0]
        assert error { $empty | vulkan matrix softmax --axis 1 }
        assert error { $scores | vulkan matrix softmax --axis 2 }
        assert error { $sums | vulkan matrix softmax }
    }
    print $'math Nu tests passed: ($device)'
}
