import Foundation
import Vision
import ImageIO

struct TextRegion: Codable {
    let text: String
    let confidence: Float
    let x: Double
    let y: Double
    let width: Double
    let height: Double
}

guard CommandLine.arguments.count > 1 else {
    exit(1)
}

do {
    let url = URL(
        fileURLWithPath: CommandLine.arguments[1]
    )

    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true

    let handler = VNImageRequestHandler(
        url: url,
        options: [:]
    )

    try handler.perform([request])

    var regions: [TextRegion] = []

    for observation in request.results ?? [] {
        guard let candidate =
            observation.topCandidates(1).first
        else { continue }

        let box = observation.boundingBox

        regions.append(TextRegion(
            text: candidate.string,
            confidence: candidate.confidence,
            x: Double(box.minX),
            y: Double(1 - box.maxY),
            width: Double(box.width),
            height: Double(box.height)
        ))
    }

    let encoder = JSONEncoder()
    encoder.outputFormatting = [
        .prettyPrinted,
        .sortedKeys
    ]

    let output = try encoder.encode(regions)

    print(String(decoding: output, as: UTF8.self))

} catch {
    FileHandle.standardError.write(
        Data("\(error)\n".utf8)
    )
    exit(2)
}
