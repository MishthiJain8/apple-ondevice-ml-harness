import SwiftUI

struct ContentView: View {
    @State private var features = "5.1, 3.5, 1.4, 0.2"
    @State private var prediction = "Add a Core ML model to run on-device inference."

    private let runner = ModelRunner()

    var body: some View {
        NavigationStack {
            Form {
                Section("Input Features") {
                    TextField("Comma-separated values", text: $features)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                }

                Section("Prediction") {
                    Text(prediction)
                }

                Button("Run Local Inference") {
                    prediction = runner.predict(from: features)
                }
            }
            .navigationTitle("On-Device ML")
        }
    }
}

#Preview {
    ContentView()
}

