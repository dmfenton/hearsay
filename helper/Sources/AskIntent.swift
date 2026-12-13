import AppIntents
import Foundation

/// "Ask Hearsay" for Siri, Spotlight and Shortcuts. Runs `hearsay ask` on this Mac; only the
/// question and the short answer pass through Siri.
struct AskTextsIntent: AppIntent {
    static let title: LocalizedStringResource = "Ask My Texts"
    static let description = IntentDescription(
        "Answers a question from your text messages with a model on this Mac. Nothing leaves the Mac.")
    static let openAppWhenRun = false

    @Parameter(title: "Question", requestValueDialog: "What do you want to know from your texts?")
    var question: String

    static var parameterSummary: some ParameterSummary {
        Summary("Ask my texts \(\.$question)")
    }

    func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
        let reply = await Answerer().answer(question)
        return .result(value: reply, dialog: IntentDialog(stringLiteral: reply))
    }
}

struct HearsayShortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(
            intent: AskTextsIntent(),
            phrases: ["Ask my texts in \(.applicationName)", "Ask \(.applicationName) about my texts"],
            shortTitle: "Ask My Texts",
            systemImageName: "bubble.left.and.text.bubble.right")
    }
}

/// Runs `~/.local/bin/hearsay ask --json` and returns its answer, or a short explanation.
struct Answerer: Sendable {
    var command = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".local/bin/hearsay")

    func answer(_ question: String) async -> String {
        guard FileManager.default.isExecutableFile(atPath: command.path) else {
            return "Hearsay isn't set up on this Mac yet."
        }
        guard let output = try? await run(["ask", "--json", question]),
              let object = try? JSONSerialization.jsonObject(with: output) as? [String: Any],
              let status = object["status"] as? String
        else { return "I couldn't get an answer from your texts." }
        if status == "model_unavailable" { return "Hearsay's model isn't available right now." }
        if status == "texts_unavailable" { return "Hearsay can't read your texts yet. Open Hearsay to allow it." }
        let answer = (object["answer"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return answer.isEmpty ? "I couldn't get an answer from your texts." : answer
    }

    private func run(_ arguments: [String]) async throws -> Data {
        let process = Process()
        process.executableURL = command
        process.arguments = arguments
        let output = Pipe()
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        process.standardInput = FileHandle.nullDevice
        let finished = AsyncStream<Void> { continuation in
            process.terminationHandler = { _ in continuation.finish() }
        }
        try process.run()
        // No timeout of its own: when Siri gives up, it cancels the task, which stops the command.
        return await withTaskCancellationHandler {
            let reading = Task.detached { output.fileHandleForReading.readDataToEndOfFile() }
            for await _ in finished {}
            return await reading.value
        } onCancel: {
            process.terminate()
        }
    }
}
