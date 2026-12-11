#[cfg(test)]
mod tests {
    use hanzo::execution::deterministic::arithmetic::*;

    #[test]
    fn test_bit_identical_rounding() {
        let val: i64 = 100;
        let scale = 2;
        let result = round_scale(val, scale);
        // Expected: 100 >> 2 = 25
        assert_eq!(result, 25);
    }

    #[test]
    fn test_saturating_overflow() {
        let a = i32::MAX;
        let b = 1;
        assert_eq!(add_saturating(a, b), i32::MAX);
    }
}
