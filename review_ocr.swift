// Local macOS Vision OCR. Image bytes arrive on stdin; no image files or logging.
import Foundation
import Vision
import ImageIO

let data = FileHandle.standardInput.readDataToEndOfFile()
guard !data.isEmpty, data.count <= 24 * 1024 * 1024 else { exit(2) }
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.recognitionLanguages = ["zh-Hans", "en-US"]
request.usesLanguageCorrection = false
request.minimumTextHeight = 0.006
do {
    try VNImageRequestHandler(data: data, options: [:]).perform([request])
    let rows: [[String: Any]] = (request.results ?? []).compactMap { observation in
        guard let text = observation.topCandidates(1).first else { return nil }
        let b = observation.boundingBox
        return ["text": text.string, "x": b.midX, "y": 1 - b.midY,
                "width": b.width, "height": b.height, "confidence": text.confidence]
    }
    FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: rows))
} catch { exit(3) }
