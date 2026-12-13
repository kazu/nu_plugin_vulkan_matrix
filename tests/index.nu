plugin use vulkan_matrix
use std/assert

def rows [indices: list<int>] {
    vulkan matrix gather 0 $indices
}

let devices = vulkan matrix devices | get device
let device = $devices | first
let values = [[1.0 2.0 3.0] [4.0 5.0 6.0]]
for dtype in [f32 f64] {
    let a = $values | vulkan matrix from-nu --device $device --dtype $dtype
    let t = $a | vulkan matrix permute [1 0]
    assert equal $t.shape [3 2]
    assert equal ($t | vulkan matrix into-nu) ($a | vulkan matrix transpose | vulkan matrix into-nu)
    assert error { $t | vulkan matrix reshape 6 }
    let p = $a | vulkan matrix reshape 1 2 3 | vulkan matrix permute [2 0 1]
    assert equal $p.shape [3 1 2]
    assert equal ($p | vulkan matrix permute [1 2 0] | vulkan matrix reshape 2 3 | vulkan matrix into-nu) $values

    let ids = [1 0 1]
    let expected = $ids | each {|i| $values | get $i }
    assert equal ($a | rows $ids | vulkan matrix into-nu) $expected
    assert equal ($t | rows [2 0 2] | vulkan matrix into-nu) [[3.0 6.0] [1.0 4.0] [3.0 6.0]]
    assert equal ($t | vulkan matrix gather 1 $ids | vulkan matrix transpose | vulkan matrix into-nu) $expected
    let partition = {|start end| $t | vulkan matrix slice 0 $start $end }
    let head = do $partition 0 1
    let tail = do $partition 1 3
    assert equal ($tail | vulkan matrix reshape 4 | vulkan matrix into-nu) [2.0 5.0 3.0 6.0]
    let joined = $head | vulkan matrix concat 0 $tail
    assert equal $joined.dtype $dtype
    assert equal $joined.device $device
    assert equal ($joined | vulkan matrix transpose | vulkan matrix into-nu) $values
    assert equal ($t | vulkan matrix concat 1 $t | vulkan matrix slice 1 1 3 | vulkan matrix into-nu) [[4.0 1.0] [5.0 2.0] [6.0 3.0]]

    let empty = $a | vulkan matrix slice 1 3 3
    assert equal $empty.shape [2 0]
    assert equal ($a | vulkan matrix gather 0 []).shape [0 3]
    assert equal ($empty | vulkan matrix concat 1 $a | vulkan matrix into-nu) $values
    assert equal ($a | vulkan matrix concat 1 $empty | vulkan matrix into-nu) $values
    assert error { $a | vulkan matrix slice 0 2 1 }
    assert error { $a | vulkan matrix slice 0 0 3 }
    assert error { $a | vulkan matrix slice 1 (-1) 2 }
    assert error { $a | vulkan matrix slice 2 0 1 }
    assert error { $a | vulkan matrix permute [0 0] }
    assert error { $a | vulkan matrix permute [0 2] }
    assert error { $a | vulkan matrix permute [1] }
    assert error { $a | vulkan matrix gather 0 [0 2] }
    assert error { $a | vulkan matrix gather 1 [-1] }
    assert error { $a | vulkan matrix gather 2 [] }
    assert error { $a | vulkan matrix concat 0 $t }
    assert error { $a | vulkan matrix concat 2 $a }
    let other_dtype = if $dtype == 'f32' { 'f64' } else { 'f32' }
    let other = $values | vulkan matrix from-nu --device $device --dtype $other_dtype
    assert error { $a | vulkan matrix concat 0 $other }
    for peer in ($devices | skip 1) {
        let b = $values | vulkan matrix from-nu --device $peer --dtype $dtype
        assert error { $a | vulkan matrix concat 0 $b }
    }
    assert equal ($a | vulkan matrix into-nu) $values
}
print 'index Nu tests passed'
