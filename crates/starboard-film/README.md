# starboard-film

Records a shot from a game on starboard, frame by frame, with picture and
sound in lockstep: a fixed frame clock at any rational rate, camera paths,
PNG or `ffmpeg` output, the mix of `starboard-audio` as a WAV, and a report of
anything that went wrong.

See [docs/filming.md](../../docs/filming.md) to adopt it, and
`examples/toy_film.rs` for a working loop:

```sh
cargo run -p starboard-film --example toy_film -- --video
```
