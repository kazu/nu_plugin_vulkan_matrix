# Run with the plugin registered in an isolated Nu environment on Linux.
plugin use vulkan_matrix
use std/assert

const side = 4096

def memory [pid: int] {
    open --raw $'/proc/($pid)/status'
    | lines
    | parse --regex '^Vm(?<name>RSS|Size|Peak|HWM):\s+(?<size>\d+) kB'
    | into int size
    | transpose -ird
}

def sample [monitor: record] {
    let plugin = memory $monitor.pid
    let shell = memory $nu.pid
    let vram = (open --raw $monitor.fd | lines
        | parse --regex '^drm-resident-vram:\s+(?<size>\d+) KiB' | get 0.size | into int)
    if $plugin.Peak > 3670016 or $shell.Peak > 3670016 {
        error make {msg: $'Process approaching 4 GiB limit: ($plugin) ($shell)'}
    }
    {plugin: $plugin, shell: $shell, vram: $vram}
}

def prepare [path: path, blocks: int, monitor: record] {
    let total = $blocks * $side + 3
    let zeros = vulkan matrix zeros $side $side --device d1 --dtype f32
    for i in 0..$blocks {
        let chunk = if $i == $blocks {
            vulkan matrix zeros 3 $side --device d1 --dtype f32
        } else { $zeros }
        # Exact powers of two make each f32 reduction independently checkable.
        let value = 2 ** ($i mod 8)
        ($chunk + $value) | vulkan matrix to-npy $path --start ($i * $side) --total $total
        if $i mod 8 == 0 {
            let usage = sample $monitor
            print $'write ($i) plugin RSS/VSZ KiB ($usage.plugin.RSS)/($usage.plugin.Size) Nu ($usage.shell.RSS)/($usage.shell.Size) VRAM ($usage.vram)'
        }
    }
    assert equal (vulkan matrix npy-progress $path) 0
}

def scan [path: path, blocks: int, monitor: record, prefetch: bool] {
    mut sum = 0.0
    mut seen = 0
    mut load = 0ns
    mut compute = 0ns
    mut samples = []
    let begin = date now
    for range in (vulkan matrix npy-chunks $path --rows $side) {
        let start = date now
        let chunk = (vulkan matrix from-npy $path --device d1 --start $range.start
            --rows $range.rows --prefetch=$prefetch)
        let loaded = date now
        let value = $chunk | vulkan matrix sum
        let reduced = date now
        $load += $loaded - $start
        $compute += $reduced - $loaded
        assert equal $range.start ($seen * $side)
        let rows = if $seen == $blocks { 3 } else { $side }
        assert equal $value (($rows * $side * (2 ** ($seen mod 8))) | into float)
        $sum += $value
        if $seen mod 8 == 0 or $seen == $blocks {
            $samples = ($samples | append (sample $monitor))
        }
        $seen += 1
    }
    assert equal $seen ($blocks + 1)
    {
        prefetch: $prefetch, chunks: $seen, sum: $sum
        elapsed_ns: (((date now) - $begin) | into int)
        load_ns: ($load | into int), compute_ns: ($compute | into int)
        plugin_kib: ($samples | last | get plugin)
        shell_kib: ($samples | last | get shell)
        sampled_vram_kib: ($samples | get vram | math max)
    }
}

def main [--blocks: int = 128, --rounds: int = 3] {
    assert ($blocks > 0 and $rounds > 0)
    let gpu = vulkan matrix devices | where device == d1 | first
    assert ($gpu.name | str contains 'RX 7600')
    let pid = plugin list | where name == vulkan_matrix | first | get pid
    let warm = vulkan matrix zeros $side $side --device d1 --dtype f32
    assert equal ($warm | vulkan matrix sum) 0.0
    let fd = (glob $'/proc/($pid)/fdinfo/*'
        | where {|f| open --raw $f | lines | any {str starts-with 'drm-resident-vram:'} } | first)
    let monitor = {pid: $pid, fd: $fd}
    print ({gpu: $gpu, payload: (($blocks * $side + 3) * $side * 4), initial: (sample $monitor)} | to nuon)
    let dir = mktemp -d -p /var/tmp vulkan-rows-XXXXXXXX
    let path = $dir | path join data.npy
    try {
        prepare $path $blocks $monitor
        # Exercise the partial tail reduction once before the timed scans.
        let tail = vulkan matrix from-npy $path --device d1 --start ($side * $blocks) --rows 3
        assert equal ($tail | vulkan matrix sum) ((3 * $side * (2 ** ($blocks mod 8))) | into float)
        for round in 1..$rounds {
            for prefetch in [false true] {
                print (scan $path $blocks $monitor $prefetch | insert round $round | to nuon)
            }
        }
    } catch {|err|
        rm -r $dir
        error make $err
    }
    rm -r $dir
}
