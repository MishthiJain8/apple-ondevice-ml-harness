import Foundation

struct ModelRunner {
    func predict(from rawInput: String) -> String {
        let values = rawInput
            .split(separator: ",")
            .compactMap { Double($0.trimmingCharacters(in: .whitespacesAndNewlines)) }

        guard !values.isEmpty else {
            return "Enter numeric features first."
        }

        // Replace this stub with generated Core ML model code after exporting a .mlmodel file.
        let formatted = values.map { String(format: "%.2f", $0) }.joined(separator: ", ")
        return "Parsed \(values.count) local features: \(formatted)"
    }
}

