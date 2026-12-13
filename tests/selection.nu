plugin use vulkan_matrix
use std/assert

let device = $env.VM_GPU? | default (vulkan matrix devices | get device | first)
for dtype in [f32 f64] {
    let scores = [NaN -inf 3.0 inf 3.0 inf -0.0 0.0 NaN -inf]
    let x = $scores | vulkan matrix from-nu --device $device --dtype $dtype
    assert equal ($x | vulkan matrix argmax) 3
    assert equal ($x | vulkan matrix top-k 1) [3]
    assert equal ($x | vulkan matrix top-k 8) [3 5 2 4 6 7 1 9]
    assert error { $x | vulkan matrix top-k 9 }
    assert error { $x | vulkan matrix top-k 11 }
    assert error { $x | vulkan matrix top-k 0 }
    assert error { $x | vulkan matrix top-k (-1) }
    let missing = [NaN NaN] | vulkan matrix from-nu --device $device --dtype $dtype
    assert error { $missing | vulkan matrix argmax }
    assert error { $missing | vulkan matrix top-k 1 }
    let empty = $x | vulkan matrix slice 0 0 0
    assert error { $empty | vulkan matrix argmax }
    assert error { $empty | vulkan matrix top-k 1 }
    let matrix = $x | vulkan matrix reshape 2 5
    assert error { $matrix | vulkan matrix argmax }
    assert error { $matrix | vulkan matrix top-k 1 }

    let lowest = [NaN -inf] | vulkan matrix from-nu --device $device --dtype $dtype
    assert equal ($lowest | vulkan matrix argmax) 1
    let values = 0..<1027 | each {|i| (($i * 13) mod 257) - 300 }
    let expected = $values | enumerate | sort-by {|row| 0 - $row.item } index | first 13 | get index
    let logits = $values | vulkan matrix from-nu --device $device --dtype $dtype
    assert equal ($logits | vulkan matrix argmax) $expected.0
    assert equal ($logits | vulkan matrix top-k 13) $expected
    assert equal ($logits | vulkan matrix into-nu) $values
}
print 'selection Nu tests passed'
