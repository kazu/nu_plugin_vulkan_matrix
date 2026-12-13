plugin use vulkan_matrix
use std/assert

def main [--device: string = 'd0'] {
    let path = $env.TMPDIR? | default '/tmp' | path join $'q8-(random uuid).gguf'
    # GGUF v3: one [2, 32] tensor named "w", data aligned to 32 bytes.
    let header = 0x[47475546 03000000 0100000000000000 0000000000000000
        0100000000000000 77 02000000 2000000000000000 0200000000000000
        08000000 0000000000000000] | bytes add --end (0..<31 | each { 0x[00] } | bytes collect)
    let row1 = 0x[0038 02fe8004] | bytes add --end (0..<28 | each { 0x[00] } | bytes collect)
    let row2 = 0x[0040] | bytes add --end (0..<32 | each { 0x[01] } | bytes collect)
    [$header $row1 $row2] | bytes collect | save $path
    try {
        let w = vulkan matrix from-gguf $path w --device $device
        assert equal $w.shape [2 32]
        assert equal $w.dtype q8_0
        let data = 1..32 | each { into float }
        let x = $data | vulkan matrix from-nu --dtype f32 --device $device
        assert equal ($x | vulkan matrix q8-multiply $w | vulkan matrix into-nu) [-185.0 1056.0]
        # Applying -128 before its 0.5 scale would overflow this finite product.
        let big = 2.0 ** 121
        let v = 0..<32 | each {|i| if $i == 2 { $big } else { 0.0 } }
        let xbig = $v | vulkan matrix from-nu --dtype f32 --device $device
        let y = $xbig | vulkan matrix q8-multiply $w | vulkan matrix into-nu
        assert equal $y [($big * -64.0) ($big * 2.0)]
        let batch = $x | vulkan matrix reshape 1 32
        let stacked = $batch | vulkan matrix concat 0 $batch
        assert equal ($stacked | vulkan matrix q8-multiply $w | vulkan matrix into-nu) [[-185.0 1056.0] [-185.0 1056.0]]
        assert error { $w | vulkan matrix into-nu }
        assert error { $w | vulkan matrix exp }
        assert error { $x | vulkan matrix q8-multiply $x }
        assert error { $x | vulkan matrix slice 0 0 31 | vulkan matrix q8-multiply $w }
    } catch {|err|
        rm $path
        error make $err
    }
    rm $path
}
