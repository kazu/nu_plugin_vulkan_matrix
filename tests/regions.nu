plugin use vulkan_matrix
use std/assert

def main [--device: string = 'd0'] {
    let dir = mktemp -d
    try {
        let src = $dir | path join src.npy
        let dst = $dir | path join dst.npy
        # Calling the same plugin with an open output stream retains workers.
        let many = $dir | path join many.npy
        vulkan matrix zeros 129 1 --device $device --dtype f32 | vulkan matrix to-npy $many
        let pid = plugin list | where name == vulkan_matrix | first | get pid
        let threads = {|| ls $"/proc/($pid)/task" | length }
        let initial = do $threads
        assert equal (vulkan matrix npy-chunks $many --start 127 --rows 1 --limit 1) [
            {start: 127 rows: 1 total: 129}
        ]
        assert error { vulkan matrix npy-chunks $many --rows 1 --limit 0 }
        for chunk in (vulkan matrix npy-chunks $many --rows 1) {
            let x = vulkan matrix from-npy $many --device $device --start $chunk.start --rows 1
            assert equal ($x | vulkan matrix sum) 0.0
            if $chunk.start == 16 { assert ((do $threads) < $initial + 16) }
        }
        let matrix = [[1 2 3] [4 5 6] [7 8 9] [10 11 12] [13 14 15]] | vulkan matrix from-nu --device $device --dtype f32
        $matrix | vulkan matrix to-npy $src
        assert equal (vulkan matrix npy-chunks $src --rows 2 | collect) [
            {start: 0 rows: 2 total: 5} {start: 2 rows: 2 total: 5} {start: 4 rows: 1 total: 5}
        ]
        assert error { vulkan matrix npy-chunks $src --rows 0 }
        assert error { vulkan matrix from-npy $src --device $device --start 4 --rows 2 }
        assert error { vulkan matrix from-npy $src --device $device --start 1 }
        assert error { vulkan matrix from-npy $src --device $device --start 0 --rows 0 }
        assert error { vulkan matrix from-npy $src --device $device --start (-1) --rows 2 }
        assert error { vulkan matrix from-npy $src --device $device --prefetch }
        assert error { vulkan matrix from-npy $src --device $device --start 1 --rows 1 --shared }
        let first = vulkan matrix from-npy $src --device $device --start 0 --rows 2 --shared
        assert equal ($first | vulkan matrix into-nu) [[1.0 2.0 3.0] [4.0 5.0 6.0]]
        assert equal (vulkan matrix npy-progress $dst) 0
        $first | vulkan matrix to-npy $dst --start 0 --total 5
        assert (not ($dst | path exists))
        assert equal (vulkan matrix npy-progress $dst) 2
        assert error { $first | vulkan matrix to-npy $dst --start 0 --total 5 }
        assert error { $first | vulkan matrix to-npy $dst --start 3 --total 5 }
        assert error { $first | vulkan matrix to-npy $dst --start 2 --total 6 }
        assert error { [[1 2 3]] | vulkan matrix from-nu --device $device | vulkan matrix to-npy $dst --start 2 --total 5 }
        assert error { $first | vulkan matrix transpose | vulkan matrix to-npy $dst --start 2 --total 5 }
        let start = vulkan matrix npy-progress $dst
        let partial = (vulkan matrix npy-chunks $src --start $start --rows 2 | each {|chunk|
            let part = vulkan matrix from-npy $src --device $device --start $chunk.start --rows $chunk.rows --prefetch
            $part | vulkan matrix to-npy $dst --start $chunk.start --total $chunk.total
            $part | vulkan matrix sum
        } | math sum)
        assert equal ($partial + ($first | vulkan matrix sum)) ($matrix | vulkan matrix sum)
        assert equal (vulkan matrix from-npy $dst --device $device | vulkan matrix into-nu) ($matrix | vulkan matrix into-nu)
        assert error { $first | vulkan matrix to-npy $dst --start 0 --total 2 }
        $first | vulkan matrix transpose | vulkan matrix to-npy $dst --start 0 --total 3 --force
        assert equal (vulkan matrix from-npy $dst --device $device | vulkan matrix into-nu) [[1.0 4.0] [2.0 5.0] [3.0 6.0]]

        # Cross a 4 KiB boundary and bind the following page directly.
        let vector = $dir | path join vector.npy
        let values = seq 0 1024 | vulkan matrix from-nu --device $device --dtype f32
        $values | vulkan matrix to-npy $vector
        assert equal (vulkan matrix from-npy $vector --device $device --start 1023 --rows 2 | vulkan matrix into-nu) [1023.0 1024.0]
        assert equal (vulkan matrix from-npy $vector --device $device --start 1024 --rows 1 --shared | vulkan matrix into-nu) [1024.0]
    } catch {|err|
        rm -r $dir
        error make $err
    }
    rm -r $dir
    print 'NPY region checks passed'
}
