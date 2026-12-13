plugin use vulkan_matrix

def check [ok: bool, message: string] {
    if not $ok { error make {msg: $message} }
}

def main [--device: string = 'd0'] {
    let dir = (($env.TMPDIR? | default '/tmp') | path join $'vulkan-npy-(random uuid)')
    mkdir $dir
    try {
        let dims = 1..65 | each { 1 }
        let deep = 1.0 | vulkan matrix from-nu --device $device --shape $dims
        let high = $dir | path join deep.npy
        $deep | vulkan matrix to-npy $high
        let loaded_deep = vulkan matrix from-npy $high --device $device
        let rejected = try { $loaded_deep | vulkan matrix into-nu | ignore; false } catch {|err| $err.rendered =~ 'up to 64 axes' }
        check $rejected 'reject excessive Nu list depth'
        check (($loaded_deep | vulkan matrix reshape 1 | vulkan matrix into-nu) == [1.0]) 'flatten deep NPY'
        let path = ($dir | path join 'matrix.npy')
        let a = [[1.0 2.0 3.0] [4.0 5.0 6.0]] | vulkan matrix from-nu --device $device
        $a | vulkan matrix to-npy $path
        let loaded = vulkan matrix from-npy $path --device $device
        check (($loaded | vulkan matrix into-nu) == ($a | vulkan matrix into-nu)) 'NPY roundtrip'
        let scaled = $loaded | vulkan matrix scale 2
        $scaled | vulkan matrix to-npy ($dir | path join 'scaled.npy')
        check ((vulkan matrix from-npy ($dir | path join 'scaled.npy') --device $device | vulkan matrix into-nu) == ($scaled | vulkan matrix into-nu)) 'computed GPU value output'
        let shared = vulkan matrix from-npy $path --device $device --shared
        check (($shared | vulkan matrix into-nu) == [[1.0 2.0 3.0] [4.0 5.0 6.0]]) 'shared mapping'
        let shared_scaled = $shared | vulkan matrix scale 3
        check (($shared_scaled | vulkan matrix into-nu) == [[3.0 6.0 9.0] [12.0 15.0 18.0]]) 'compute from shared mapping'
        check (($shared | vulkan matrix into-nu) == [[1.0 2.0 3.0] [4.0 5.0 6.0]]) 'shared input is immutable'
        let transposed = $a | vulkan matrix transpose
        $transposed | vulkan matrix to-npy ($dir | path join 'transpose.npy')
        check ((vulkan matrix from-npy ($dir | path join 'transpose.npy') --device $device | vulkan matrix into-nu) == [[1.0 4.0] [2.0 5.0] [3.0 6.0]]) 'strided GPU output'
        let overwrite = try { $scaled | vulkan matrix to-npy $path; false } catch { true }
        check $overwrite 'existing file must be protected'
        check ((vulkan matrix from-npy $path --device $device | vulkan matrix into-nu) == ($a | vulkan matrix into-nu)) 'failed overwrite preserves original payload'
        check (try { $a | vulkan matrix to-npy ($dir | path join 'missing' 'output.npy'); false } catch { true }) 'missing output directory is rejected'
        $scaled | vulkan matrix to-npy $path --force
        check ((vulkan matrix from-npy $path --device $device | vulkan matrix into-nu) == ($scaled | vulkan matrix into-nu)) 'explicit overwrite'
        check (($shared | vulkan matrix into-nu) == [[1.0 2.0 3.0] [4.0 5.0 6.0]]) 'shared mapping survives atomic replacement'
        let single = [1.5 2.5 3.5] | vulkan matrix from-nu --device $device --dtype f32
        $single | vulkan matrix to-npy ($dir | path join 'f32.npy')
        check ((vulkan matrix from-npy ($dir | path join 'f32.npy') --device $device --shared | vulkan matrix into-nu) == [1.5 2.5 3.5]) 'f32 vector shared roundtrip'
        let volume = $a | vulkan matrix reshape 2 1 3 | vulkan matrix transpose
        let batch = $single | vulkan matrix reshape 1 1 3 1
        for tensor in [$volume $batch] {
            let file = $dir | path join $'($tensor.dtype)-tensor.npy'
            $tensor | vulkan matrix to-npy $file
            for share in [false true] {
                let restored = vulkan matrix from-npy $file --device $device --shared=$share
                check ($restored.shape == $tensor.shape) 'tensor NPY shape'
                check ($restored.dtype == $tensor.dtype) 'tensor NPY dtype'
                check (($restored | vulkan matrix into-nu) == ($tensor | vulkan matrix into-nu)) 'tensor NPY values'
            }
        }
        # A standard v1 file with an 80-byte header, not a page-sized header.
        let dict = "{'descr':'<f8','fortran_order':False,'shape':(1,),}"
        let ordinary = (0x[93 4e 55 4d 50 59 01 00 46 00] | bytes add --end ($dict | fill -w 69 -a l | encode utf-8) | bytes add --end 0x[0a 00 00 00 00 00 00 f8 3f])
        $ordinary | save --raw ($dir | path join 'ordinary.npy')
        let relative = do { cd $dir; vulkan matrix from-npy ordinary.npy --device $device }
        check (($relative | vulkan matrix into-nu) == [1.5]) 'ordinary 80-byte NPY header and Nu cwd'
        ($ordinary | bytes at 0..86) | save --raw ($dir | path join 'truncated.npy')
        check (try { vulkan matrix from-npy ($dir | path join 'truncated.npy') --device $device; false } catch { true }) 'truncated NPY is rejected'
        # A leading zero must not hide an overflowing product of trailing strides.
        let invalid = "{'descr':'<f8','fortran_order':False,'shape':(0,18446744073709551615,2),}"
        let bad = $dir | path join 'invalid.npy'
        (0x[93 4e 55 4d 50 59 01 00 76 00] | bytes add --end ($invalid | fill -w 117 -a l | encode utf-8) | bytes add --end 0x[0a]) | save --raw $bad
        check (try { vulkan matrix from-npy $bad --device $device; false } catch { true }) 'invalid dimensions are rejected'
        check (($a | vulkan matrix into-nu) == [[1.0 2.0 3.0] [4.0 5.0 6.0]]) 'malformed input keeps the plugin alive'
    } catch {|err|
        rm -rf $dir
        error make $err
    }
    rm -rf $dir
}
