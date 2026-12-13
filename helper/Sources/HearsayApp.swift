import AppKit
import SwiftUI

@main
enum Entry {
    static func main() {
        let arguments = CommandLine.arguments.dropFirst()
        if arguments.contains("--export") {
            // launchd runs this on request; macOS attributes the read to Hearsay alone.
            do {
                try Export.run()
                exit(0)
            } catch {
                FileHandle.standardError.write(Data("export_failed\n".utf8))
                exit(1)
            }
        }
        if arguments.contains("--check") {
            print(Export.hasMessagesAccess() ? "messages: ok" : "messages: no_access")
            exit(0)
        }
        HearsayApp.main()
    }
}

struct HearsayApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        Window("Hearsay", id: "setup") {
            SetupView()
                .frame(width: 560)
                .fixedSize()
        }
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentSize)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}
