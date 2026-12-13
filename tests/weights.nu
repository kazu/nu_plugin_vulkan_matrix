plugin use vulkan_matrix
use std/assert

def le64 [n: number] { $n | into binary --endian little }
def le32 [n: int] { le64 $n | bytes at 0..<4 }
def sized [s: string] {
    let data = $s | into binary
    (le64 ($data | bytes length)) ++ $data
}
def padding [n: int] { 0..<$n | each { 0x[00] } | bytes collect }

def gguf [kind: int, offset: int, width: int, name: string] {
    let header = [
        0x[47475546] (le32 3) (le64 2) (le64 2)
        (sized 'general.alignment') (le32 4) (le32 64)
        (sized 'labels') (le32 9) (le32 8) (le64 2) (sized 'a') (sized 'b')
        (sized 'bias') (le32 1) (le64 2) (le32 28) (le64 0)
        (sized $name) (le32 2) (le64 $width) (le64 2) (le32 $kind) (le64 $offset)
    ] | bytes collect
    $header ++ (padding ((64 - (($header | bytes length) mod 64)) mod 64)) ++ (le64 0.5) ++ (le64 -1.5) ++ (padding 48)
}

def main [--device: string = 'd0'] {
    let dir = mktemp -d
    try {
        let safe = $dir | path join 'model.safetensors'
        let model = $dir | path join 'model.gguf'
        let bad = $dir | path join 'bad'
        let weights = 0x[0000803f 00000040 00004040 00008040 0000a040 0000c040]
        let expected = [[1.0 2.0 3.0] [4.0 5.0 6.0]]
        let header = '{"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"bias":{"dtype":"F64","shape":[2],"data_offsets":[24,40]}}'
        let file = (sized ($header | fill -w 4088)) ++ $weights ++ (le64 0.5) ++ (le64 -1.5)
        $file | save $safe
        let w = vulkan matrix from-safetensors $safe w --device $device --shared
        assert equal $w.dtype 'f32'
        assert equal ($w | vulkan matrix into-nu) $expected
        let bias = vulkan matrix from-safetensors $safe bias --device $device
        assert equal $bias.dtype 'f64'
        assert equal ($bias | vulkan matrix into-nu) [0.5 -1.5]
        assert error { vulkan matrix from-safetensors $safe absent --device $device }
        assert error { vulkan matrix from-safetensors $safe bias --device $device --shared }
        $file | bytes at 0..<-1 | save $bad
        assert error { vulkan matrix from-safetensors $bad bias --device $device }
        (sized ($header | str replace '[24,40]' '[23,39]')) ++ $weights ++ (padding 16) | save -f $bad
        assert error { vulkan matrix from-safetensors $bad w --device $device }
        (sized ($header | str replace 'F32' 'I32')) ++ $weights ++ (padding 16) | save -f $bad
        assert error { vulkan matrix from-safetensors $bad w --device $device }

        (gguf 0 64 3 w) ++ $weights | save $model
        let matrix = vulkan matrix from-gguf $model w --device $device
        assert equal $matrix.shape [2 3]
        assert equal $matrix.dtype 'f32'
        assert equal ($matrix | vulkan matrix into-nu) $expected
        assert equal (vulkan matrix from-gguf $model bias --device $device | vulkan matrix into-nu) [0.5 -1.5]
        assert error { vulkan matrix from-gguf $model absent --device $device }
        for invalid in [
            (gguf 0 64 3 w)
            ((gguf 0 0 3 w) ++ $weights)
            ((gguf 0 65 3 w) ++ (padding 32))
            ((gguf 0 64 3 bias) ++ $weights)
            ((gguf 99 64 3 w) ++ $weights)
            ((gguf 8 64 31 w) ++ (padding 68))
            ((gguf 8 64 32 w) ++ (padding 67))
        ] {
            $invalid | save -f $bad
            assert error { vulkan matrix from-gguf $bad bias --device $device }
        }
        (gguf 8 64 32 w) ++ (padding 68) | save -f $bad
        assert error { vulkan matrix from-gguf $bad w --device $device --shared }
        let q = vulkan matrix from-gguf $bad w --device $device
        assert equal $q.dtype 'q8_0'
        assert equal $q.shape [2 32]
    } catch {|e|
        rm -r $dir
        error make $e.raw
    }
    rm -r $dir
    print 'weight selection checks passed'
}
