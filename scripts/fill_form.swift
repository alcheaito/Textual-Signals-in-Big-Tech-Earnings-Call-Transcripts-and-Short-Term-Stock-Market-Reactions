import Foundation
import PDFKit
import AppKit

let inputPath = "/Users/alcheaito/Downloads/BUSA 613 - Independent Study Request Form.pdf"
let outputPath = "/Users/alcheaito/Desktop/McGill/Independent Study /BUSA_620_Independent_Study_Request_Filled.pdf"

guard let source = PDFDocument(url: URL(fileURLWithPath: inputPath)),
      let page = source.page(at: 0) else {
    fputs("Failed to open source PDF.\n", stderr)
    exit(1)
}

let pageBounds = page.bounds(for: .mediaBox)

let pdf = PDFDocument()
let newPage = PDFPage()

let data = NSMutableData()
guard let consumer = CGDataConsumer(data: data as CFMutableData),
      let context = CGContext(consumer: consumer, mediaBox: nil, nil) else {
    fputs("Failed to create PDF context.\n", stderr)
    exit(1)
}

context.beginPDFPage([
    kCGPDFContextMediaBox as String: CGRect(x: 0, y: 0, width: pageBounds.width, height: pageBounds.height)
] as CFDictionary)

page.draw(with: .mediaBox, to: context)

func draw(_ text: String, x: CGFloat, y: CGFloat, size: CGFloat = 11, weight: NSFont.Weight = .regular) {
    let font = NSFont.systemFont(ofSize: size, weight: weight)
    let attrs: [NSAttributedString.Key: Any] = [
        .font: font,
        .foregroundColor: NSColor.black
    ]
    let attributed = NSAttributedString(string: text, attributes: attrs)
    let line = CTLineCreateWithAttributedString(attributed)
    context.textPosition = CGPoint(x: x, y: y)
    CTLineDraw(line, context)
}

let title = "Textual Signals in Big Tech Earnings Call Transcripts and Short-Term Stock Market Reactions"
let briefLines = [
    "This independent study examines whether the language used in Big Tech earnings call",
    "transcripts contains meaningful information about short-term stock market reactions",
    "following earnings announcements. The project will analyze major technology firms",
    "over fiscal years 2023 to 2025 and compare management remarks with analyst Q&A",
    "to determine which parts of the call are most informative. It will also examine",
    "whether changes in language across quarters help explain market reactions. The study",
    "will evaluate whether earnings call language helps explain both the direction and",
    "the magnitude of post-earnings stock price reactions beyond information already",
    "reflected in market performance."
]

draw("Al Cheaito", x: 74, y: 700)
draw("260824559", x: 405, y: 700)
draw("BUSA 620", x: 122, y: 667)
draw("Winter 2026", x: 418, y: 667)
draw(title, x: 109, y: 635, size: 10)

var currentY: CGFloat = 566
for line in briefLines {
    draw(line, x: 74, y: currentY, size: 10)
    currentY -= 14
}

draw("Taha Havakhor", x: 124, y: 184)

context.endPDFPage()
context.closePDF()

guard let finalDoc = PDFDocument(data: data as Data),
      let finalPage = finalDoc.page(at: 0) else {
    fputs("Failed to finalize PDF page.\n", stderr)
    exit(1)
}

pdf.insert(finalPage, at: 0)
if !pdf.write(to: URL(fileURLWithPath: outputPath)) {
    fputs("Failed to write output PDF.\n", stderr)
    exit(1)
}

print(outputPath)
