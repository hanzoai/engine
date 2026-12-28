//! The few protobuf encodings a Core ML model file needs.
//! Field numbers are those of coremltools `mlmodel/format/{Model,MIL,FeatureTypes}.proto`.

#[derive(Default)]
pub struct Msg(pub Vec<u8>);

impl Msg {
    fn raw(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.0.push(v as u8 | 0x80);
            v >>= 7;
        }
        self.0.push(v as u8);
    }

    pub fn int(mut self, field: u32, v: i64) -> Self {
        self.raw(u64::from(field) << 3);
        self.raw(v as u64);
        self
    }

    pub fn bytes(mut self, field: u32, v: &[u8]) -> Self {
        self.raw(u64::from(field) << 3 | 2);
        self.raw(v.len() as u64);
        self.0.extend_from_slice(v);
        self
    }

    pub fn str(self, field: u32, v: &str) -> Self {
        self.bytes(field, v.as_bytes())
    }

    pub fn msg(self, field: u32, v: Msg) -> Self {
        self.bytes(field, &v.0)
    }

    /// One entry of a `map<string, message>`.
    pub fn entry(self, field: u32, key: &str, value: Msg) -> Self {
        self.msg(field, Msg::default().str(1, key).msg(2, value))
    }

    pub fn ints(self, field: u32, values: &[i64]) -> Self {
        let mut packed = Msg::default();
        for &v in values {
            packed.raw(v as u64);
        }
        self.bytes(field, &packed.0)
    }
}
