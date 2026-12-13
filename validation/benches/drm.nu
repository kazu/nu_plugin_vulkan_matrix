# Only one GPU should have been opened by the isolated plugin process.
export def main [dir: path, counter: string] {
    let matches = glob ($dir | path join '*') | where {|f|
        try { open --raw $f | str contains $counter } catch { false }
    }
    if ($matches | length) != 1 {
        error make {msg: $'Expected exactly one DRM descriptor with ($counter), found ($matches | length)'}
    }
    $matches | first
}
