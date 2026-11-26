//! Provider-independent extraction of an existing PDF text layer; never OCR.
//! Native document blocks are the rich path. `pdf-text-extract` is MIT and
//! pure Rust. The deliberate panic guard contains malformed-parser inputs;
//! the default panic hook still prints the payload to stderr.

/// Maximum number of extracted Unicode characters.
pub const PDF_TEXT_MAX_CHARS: usize = 200_000;
/// Maximum parser input size in bytes.
pub const PDF_TEXT_MAX_INPUT_BYTES: usize = 16_777_216;

/// Bounded text extracted from a PDF's existing text layer.
#[derive(Debug, PartialEq, Eq)]
pub struct PdfExtraction {
    /// Extracted text, possibly truncated.
    pub text: String,
    /// Whether the extracted text exceeded the character cap.
    pub truncated: bool,
}

fn guarded<T>(parse: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(parse))
        .unwrap_or_else(|_| Err("PDF parser panicked on malformed input".into()))
        .map_err(|reason| reason.chars().take(200).collect())
}

/// Extract an existing text layer with bounded input, output and errors.
///
/// # Errors
/// Returns a bounded reason for oversized input, parser failure or panic.
pub fn extract_text(bytes: &[u8]) -> Result<PdfExtraction, String> {
    if bytes.len() > PDF_TEXT_MAX_INPUT_BYTES {
        return Err(format!(
            "PDF exceeds {PDF_TEXT_MAX_INPUT_BYTES}-byte extraction input cap"
        ));
    }
    let text = guarded(|| pdf_text_extract::pdf_to_text(bytes).map_err(|e| e.to_string()))?;
    let truncated = text.chars().count() > PDF_TEXT_MAX_CHARS;
    let text = if truncated {
        text.chars().take(PDF_TEXT_MAX_CHARS).collect()
    } else {
        text
    };
    Ok(PdfExtraction { text, truncated })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{minimal_pdf, pdf_with_stream};

    #[test]
    fn existing_and_compressed_text_layers() {
        assert!(
            extract_text(&minimal_pdf("Hello PDF"))
                .unwrap()
                .text
                .contains("Hello PDF")
        );
        let payload = [
            120, 218, 125, 196, 193, 9, 128, 32, 24, 134, 225, 85, 222, 99, 157, 82, 9, 186, 23,
            53, 193, 55, 130, 127, 68, 40, 138, 238, 15, 110, 224, 229, 57, 197, 246, 120, 194,
            142, 94, 142, 128, 119, 14, 69, 150, 171, 228, 218, 172, 119, 139, 124, 150, 82, 153,
            187, 162, 159, 91, 3, 102, 126, 24, 36,
        ];
        let pdf = pdf_with_stream(&payload, "/Filter /FlateDecode");
        assert!(
            extract_text(&pdf)
                .unwrap()
                .text
                .contains("Compressed hello")
        );
    }

    #[test]
    fn input_output_and_error_bounds() {
        let empty = extract_text(&minimal_pdf("")).unwrap();
        assert_eq!(
            empty,
            PdfExtraction {
                text: String::new(),
                truncated: false
            }
        );
        let long = extract_text(&minimal_pdf(&"x".repeat(PDF_TEXT_MAX_CHARS + 1))).unwrap();
        assert!(long.truncated);
        assert_eq!(long.text.chars().count(), PDF_TEXT_MAX_CHARS);
        assert!(
            extract_text(&vec![0; PDF_TEXT_MAX_INPUT_BYTES + 1])
                .unwrap_err()
                .contains("16777216")
        );
        assert!(extract_text(b"%PDF-broken").unwrap_err().chars().count() <= 200);
        assert_eq!(
            guarded::<()>(|| Err("é".repeat(201))).unwrap_err(),
            "é".repeat(200)
        );
        let pdf = String::from_utf8(minimal_pdf("Hello PDF"))
            .unwrap()
            .replace("0000000000 65535 f ", "0000000000 6553 f");
        assert!(extract_text(pdf.as_bytes()).is_err());
    }
}
