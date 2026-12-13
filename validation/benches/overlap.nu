# Linux: compare a serial read with Nu page-cache prefetch during GPU work.
plugin use vulkan_matrix
use std/assert
use drm.nu

def main [--device: string = 'd1', --rounds: int = 3] {
    let dir = mktemp -d -p /var/tmp vm-overlap-XXXXXXXX
    let path = $dir | path join next.npy
    let a = (vulkan matrix zeros 4096 4096 --device $device --dtype f32) + 1.0
    try {
        $a | vulkan matrix to-npy $path
        let pid = plugin list | where name == vulkan_matrix | first | get pid
        let work = {|| $a | vulkan matrix bmm $a | vulkan matrix sum }
        for _ in 0..<3 { assert equal (do $work) 68719476736.0 }
        let fd = drm $'/proc/($pid)/fdinfo' 'drm-engine-gfx:'
        let busy = {|| open --raw $fd | lines | where $it =~ '^drm-engine-gfx:'
            | first | split words | last 2 | first | into int }
        let resident = {|| ^fincore -bnro RES $path | str trim | into int }
        for round in 1..$rounds {
            for threads in (if $round mod 2 == 1 { [1 2] } else { [2 1] }) {
                ^fadvise -a dontneed $path
                assert equal (do $resident) 0
                let start = date now
                let before = do $busy
                let result = [compute read] | par-each --threads $threads --keep-order {|op|
                    let begin = date now
                    let value = if $op == compute { do $work } else { open --raw $path | bytes length }
                    {value: $value, ns: (((date now) - $begin) | into int)}
                }
                let gfx = (do $busy) - $before
                let elapsed = ((date now) - $start) | into int
                assert equal $result.0.value 68719476736.0
                assert equal $result.1.value (do $resident)
                let next = vulkan matrix from-npy $path --device $device
                assert equal ($next | vulkan matrix sum) 16777216.0
                # GPU busy time and the read interval fit inside elapsed time.
                # Any excess is a lower bound on their intersection.
                print ({
                    round: $round, threads: $threads, elapsed_ns: $elapsed
                    gfx_ns: $gfx, read_ns: $result.1.ns
                    overlap_lower_ns: ([0 ($gfx + $result.1.ns - $elapsed)] | math max)
                } | to nuon)
            }
        }
    } catch {|err|
        rm -r $dir
        error make $err
    }
    rm -r $dir
}
