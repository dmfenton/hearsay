import AppKit
import Contacts
import SwiftUI

/// The one window Hearsay has: walks you through Full Disk Access (and, optionally, Contacts),
/// checks every second, and tells you when you're done.
@MainActor
final class Access: ObservableObject {
    @Published var messages = Export.hasMessagesAccess()
    @Published var contacts = CNContactStore.authorizationStatus(for: .contacts) == .authorized
    private var timer: Timer?

    init() {
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.refresh() }
        }
    }

    func refresh() {
        let granted = Export.hasMessagesAccess()
        if granted && !messages { try? Export.run() }
        messages = granted
        contacts = CNContactStore.authorizationStatus(for: .contacts) == .authorized
    }

    func openFullDiskAccess() {
        let pane = "x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles"
        NSWorkspace.shared.open(URL(string: pane)!)
    }

    func askForContacts() {
        Task {
            _ = await ContactNames.request()
            refresh()
            if messages { try? Export.run() }
        }
    }
}

extension Color {
    /// Hearsay's purple, from the app icon.
    static let brand = Color(red: 0.43, green: 0.30, blue: 0.90)
}

struct SetupView: View {
    @StateObject private var access = Access()

    var body: some View {
        VStack(spacing: 0) {
            header
            VStack(spacing: 14) {
                StepRow(
                    number: 1,
                    title: "Full Disk Access",
                    detail: "Lets Hearsay read Messages and WhatsApp. Nothing else on your Mac gets it.",
                    done: access.messages,
                    action: access.messages ? nil : ("Open Settings", { access.openFullDiskAccess() })
                )
                if !access.messages {
                    DragTile()
                }
                StepRow(
                    number: 2,
                    title: "Contacts",
                    detail: "Optional. Shows names instead of phone numbers.",
                    done: access.contacts,
                    action: access.contacts ? nil : ("Allow", { access.askForContacts() })
                )
            }
            .padding(.horizontal, 32)
            .padding(.vertical, 24)
            footer
        }
        .background(.background)
        .tint(.brand)
        .animation(.spring(duration: 0.35), value: access.messages)
        .animation(.spring(duration: 0.35), value: access.contacts)
    }

    private var header: some View {
        VStack(spacing: 10) {
            Image(nsImage: NSApp.applicationIconImage)
                .resizable()
                .frame(width: 84, height: 84)
                .shadow(color: .black.opacity(0.15), radius: 10, y: 4)
            Text("Let Hearsay read your texts")
                .font(.system(size: 24, weight: .semibold, design: .rounded))
            Text("A model on this Mac reads them. Claude only ever sees the answer.")
                .font(.system(size: 13))
                .foregroundStyle(.secondary)
        }
        .padding(.top, 36)
        .padding(.bottom, 8)
    }

    private var footer: some View {
        HStack {
            Image(systemName: access.messages ? "checkmark.seal.fill" : "lock.fill")
                .foregroundStyle(access.messages ? .green : .secondary)
            Text(access.messages
                 ? "All set. You can close this window and go back to Terminal."
                 : "Your texts never leave this Mac.")
                .font(.system(size: 12))
                .foregroundStyle(.secondary)
            Spacer()
            if access.messages {
                Button("Done") { NSApp.terminate(nil) }
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(.horizontal, 32)
        .padding(.vertical, 16)
        .background(.quaternary.opacity(0.5))
    }
}

struct StepRow: View {
    let number: Int
    let title: String
    let detail: String
    let done: Bool
    let action: (String, () -> Void)?

    var body: some View {
        HStack(spacing: 14) {
            ZStack {
                Circle()
                    .fill(done ? Color.green : Color.brand.opacity(0.15))
                    .frame(width: 30, height: 30)
                if done {
                    Image(systemName: "checkmark")
                        .font(.system(size: 13, weight: .bold))
                        .foregroundStyle(.white)
                        .transition(.scale.combined(with: .opacity))
                } else {
                    Text("\(number)")
                        .font(.system(size: 13, weight: .semibold, design: .rounded))
                        .foregroundStyle(Color.brand)
                }
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 14, weight: .semibold))
                Text(detail).font(.system(size: 12)).foregroundStyle(.secondary)
            }
            Spacer(minLength: 12)
            if let action {
                Button(action.0, action: action.1)
                    .buttonStyle(.borderedProminent)
                    .controlSize(.regular)
            }
        }
        .padding(14)
        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(.quaternary.opacity(0.4)))
    }
}

/// Drag the app straight into the Full Disk Access list.
struct DragTile: View {
    private let bundle = Bundle.main.bundleURL

    var body: some View {
        HStack(spacing: 12) {
            Image(nsImage: NSWorkspace.shared.icon(forFile: bundle.path))
                .resizable()
                .frame(width: 40, height: 40)
            VStack(alignment: .leading, spacing: 2) {
                Text("Drag Hearsay into the list")
                    .font(.system(size: 13, weight: .medium))
                Text("Or click + in Settings and choose Hearsay in Applications, then switch it on.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Image(systemName: "hand.draw")
                .foregroundStyle(.secondary)
        }
        .padding(12)
        .background(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(style: StrokeStyle(lineWidth: 1.5, dash: [5, 4]))
                .foregroundStyle(Color.brand.opacity(0.6))
        )
        .contentShape(Rectangle())
        .onDrag { NSItemProvider(object: bundle as NSURL) }
        .transition(.move(edge: .top).combined(with: .opacity))
    }
}
