//! Decoded sound clips. A game hands over its files' bytes once, in an order
//! it chooses, and refers to each clip by its place in that order.
use anyhow::{Context, Result, bail, ensure};

/// A clip's place in the list the [`Bank`] was decoded from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClipId(pub u32);

pub struct Clip {
    pub rate: f32,
    pub samples: Box<[f32]>,
}
impl Clip {
    /// Linear interpolation; `wrap` reads past the end from the start (loops), otherwise silence.
    #[inline]
    pub fn read(&self, position: f64, wrap: bool) -> f32 {
        let index = position as usize;
        let frac = (position - index as f64) as f32;
        let len = self.samples.len();
        let a = self.samples.get(index).copied().unwrap_or(0.0);
        let b = match self.samples.get(index + 1) {
            Some(&b) => b,
            None if wrap => self.samples[0],
            None => 0.0,
        };
        debug_assert!(index < len || !wrap);
        a + (b - a) * frac
    }
    /// Seconds at the clip's own rate.
    pub fn seconds(&self) -> f32 {
        self.samples.len() as f32 / self.rate
    }
}

pub struct Bank {
    clips: Vec<Clip>,
}
impl Bank {
    /// Decodes each file in turn: mono Ogg Vorbis or 16-bit mono PCM WAV.
    /// The first file is `ClipId(0)`. `name` labels a file in errors.
    pub fn decode<'a>(files: impl IntoIterator<Item = (&'a str, &'a [u8])>) -> Result<Bank> {
        let clips = files
            .into_iter()
            .map(|(name, bytes)| parse(bytes).with_context(|| format!("Decode sound {name}")))
            .collect::<Result<_>>()?;
        Ok(Bank { clips })
    }
    /// Clips made elsewhere, such as synthesised ones.
    pub fn from_clips(clips: Vec<Clip>) -> Bank {
        Bank { clips }
    }
    pub fn clip(&self, id: ClipId) -> &Clip {
        &self.clips[id.0 as usize]
    }
    pub fn len(&self) -> usize {
        self.clips.len()
    }
    pub fn is_empty(&self) -> bool {
        self.clips.is_empty()
    }
}

/// Long clips are best stored as Ogg Vorbis, short ones as WAV so their
/// transients stay crisp.
pub fn parse(bytes: &[u8]) -> Result<Clip> {
    if bytes.starts_with(b"OggS") {
        parse_ogg(bytes)
    } else {
        parse_wav(bytes)
    }
}

/// Mono Ogg Vorbis.
fn parse_ogg(bytes: &[u8]) -> Result<Clip> {
    let mut reader = lewton::inside_ogg::OggStreamReader::new(std::io::Cursor::new(bytes))?;
    let channels = reader.ident_hdr.audio_channels;
    ensure!(channels == 1, "Expected mono, found {channels} channels");
    let rate = reader.ident_hdr.audio_sample_rate as f32;
    let mut samples = vec![];
    while let Some(packet) = reader.read_dec_packet_generic::<Vec<Vec<f32>>>()? {
        samples.extend_from_slice(&packet[0]);
    }
    // The last page pads to a whole block; its position marks the real end.
    if let Some(end) = reader.get_last_absgp() {
        samples.truncate(end as usize);
    }
    ensure!(samples.len() > 1, "Empty sound");
    Ok(Clip {
        rate,
        samples: samples.into(),
    })
}

/// 16-bit mono PCM WAV.
fn parse_wav(bytes: &[u8]) -> Result<Clip> {
    ensure!(
        bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE",
        "Not a WAV file"
    );
    let mut at = 12;
    let mut rate = None;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let size = u32::from_le_bytes(bytes[at + 4..at + 8].try_into()?) as usize;
        let body = bytes
            .get(at + 8..at + 8 + size)
            .context("Truncated WAV chunk")?;
        match id {
            b"fmt " => {
                ensure!(body.len() >= 16, "Short WAV format chunk");
                let format = u16::from_le_bytes([body[0], body[1]]);
                let channels = u16::from_le_bytes([body[2], body[3]]);
                let bits = u16::from_le_bytes([body[14], body[15]]);
                ensure!(
                    format == 1 && channels == 1 && bits == 16,
                    "Expected 16-bit mono PCM, found format {format}, {channels} channels, {bits} bits"
                );
                rate = Some(u32::from_le_bytes(body[4..8].try_into()?) as f32);
            }
            b"data" => {
                let rate = rate.context("WAV data before format")?;
                let samples: Box<[f32]> = body
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&s| i16::from_le_bytes(s) as f32 / 32768.0)
                    .collect();
                ensure!(samples.len() > 1, "Empty WAV data");
                return Ok(Clip { rate, samples });
            }
            _ => {}
        }
        at += 8 + size + size % 2;
    }
    bail!("WAV has no data chunk")
}

/// 16-bit stereo PCM WAV of interleaved frames, for saving a recording.
pub fn encode_wav(rate: f32, stereo: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(44 + stereo.len() * 2);
    let data = (stereo.len() * 2) as u32;
    for chunk in [
        b"RIFF".as_slice(),
        &(36 + data).to_le_bytes(),
        b"WAVEfmt ",
        &16u32.to_le_bytes(),
        &1u16.to_le_bytes(),
        &2u16.to_le_bytes(),
        &(rate as u32).to_le_bytes(),
        &(rate as u32 * 4).to_le_bytes(),
        &4u16.to_le_bytes(),
        &16u16.to_le_bytes(),
        b"data",
        &data.to_le_bytes(),
    ] {
        bytes.extend_from_slice(chunk);
    }
    for s in stereo {
        bytes.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mono_wav(rate: u32, samples: &[i16]) -> Vec<u8> {
        let data = (samples.len() * 2) as u32;
        let mut b = Vec::new();
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36 + data).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&rate.to_le_bytes());
        b.extend_from_slice(&(rate * 2).to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&16u16.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&data.to_le_bytes());
        for s in samples {
            b.extend_from_slice(&s.to_le_bytes());
        }
        b
    }

    #[test]
    fn wav_decodes_in_order() {
        let a = mono_wav(8_000, &[0, 16_384, -16_384]);
        let b = mono_wav(16_000, &[1, 2]);
        let bank = Bank::decode([("a", a.as_slice()), ("b", b.as_slice())]).unwrap();
        assert_eq!(bank.len(), 2);
        assert_eq!(bank.clip(ClipId(0)).rate, 8_000.0);
        assert_eq!(&*bank.clip(ClipId(0)).samples, &[0.0, 0.5, -0.5]);
        assert_eq!(bank.clip(ClipId(1)).rate, 16_000.0);
    }

    #[test]
    fn a_bad_file_names_itself() {
        let error = Bank::decode([("broken.ogg", b"nope".as_slice())])
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("broken.ogg"));
    }

    #[test]
    fn looping_read_wraps_between_last_and_first_sample() {
        let clip = Clip {
            rate: 1.0,
            samples: vec![0.0, 1.0, 2.0].into(),
        };
        assert_eq!(clip.read(2.5, true), 1.0);
        assert_eq!(clip.read(2.5, false), 1.0);
        assert_eq!(clip.read(3.5, false), 0.0);
    }

    #[test]
    fn a_recording_encodes_as_stereo_wav() {
        let bytes = encode_wav(48_000.0, &[0.0, 1.0, -1.0, 2.0]);
        assert_eq!(bytes.len(), 44 + 8);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(i16::from_le_bytes([bytes[46], bytes[47]]), 32767);
        assert_eq!(i16::from_le_bytes([bytes[50], bytes[51]]), 32767);
    }
}
