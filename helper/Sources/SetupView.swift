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

struct SetupView: View {
    @StateObject private var access = Access()
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        VStack(spacing: 0) {
            header
            VStack(spacing: Spacing.row) {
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
            .padding(.horizontal, Spacing.pageMargin)
            .padding(.bottom, Spacing.section)
            footer
        }
        .background(Palette.surface(scheme))
        .tint(Palette.accent(scheme))
        .animation(Motion.layout, value: access.messages)
        .animation(Motion.layout, value: access.contacts)
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: Spacing.small) {
            Image(nsImage: NSApp.applicationIconImage)
                .resizable()
                .frame(width: 64, height: 64)
                .padding(.bottom, Spacing.small)
            Text("Let Hearsay read your texts")
                .font(Typography.mastheadTitle)
                .foregroundStyle(Palette.text(scheme))
            Text("A model on this Mac reads them. Claude only ever sees the answer.")
                .font(Typography.pageSubtitle)
                .foregroundStyle(Palette.secondary(scheme))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, Spacing.pageMargin)
        .padding(.top, Spacing.extraLarge)
        .padding(.bottom, Spacing.section)
    }

    private var footer: some View {
        HStack(spacing: Spacing.small) {
            Image(systemName: access.messages ? "checkmark.circle.fill" : "lock.fill")
                .foregroundStyle(access.messages ? Palette.accent(scheme) : Palette.tertiary(scheme))
                .contentTransition(.symbolEffect(.replace))
            Text(access.messages
                 ? "All set. You can close this window and go back to Terminal."
                 : "Your texts never leave this Mac.")
                .font(Typography.meta)
                .foregroundStyle(Palette.secondary(scheme))
            Spacer()
            if access.messages {
                Button("Done") { NSApp.terminate(nil) }
                    .buttonStyle(PrimaryButtonStyle())
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(.horizontal, Spacing.pageMargin)
        .padding(.vertical, Spacing.medium)
        .overlay(alignment: .top) { Rectangle().fill(Palette.divider(scheme)).frame(height: 0.5) }
    }
}

struct StepRow: View {
    @Environment(\.colorScheme) private var scheme
    let number: Int
    let title: String
    let detail: String
    let done: Bool
    let action: (String, () -> Void)?

    var body: some View {
        HStack(spacing: Spacing.row) {
            ZStack {
                Circle()
                    .fill(done ? Palette.accent(scheme) : Palette.subtle(scheme))
                    .frame(width: 28, height: 28)
                if done {
                    Image(systemName: "checkmark")
                        .font(.system(size: 12, weight: .bold))
                        .foregroundStyle(Palette.onAccent(scheme))
                        .transition(.scale.combined(with: .opacity))
                } else {
                    Text("\(number)")
                        .font(Typography.sectionLabel)
                        .foregroundStyle(Palette.secondary(scheme))
                }
            }
            .animation(Motion.pop, value: done)
            VStack(alignment: .leading, spacing: Spacing.titleToMeta) {
                Text(title)
                    .font(Typography.rowTitleEmphasis)
                    .foregroundStyle(Palette.text(scheme))
                Text(detail)
                    .font(Typography.meta)
                    .foregroundStyle(Palette.secondary(scheme))
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: Spacing.row)
            if let action {
                Button(action.0, action: action.1)
                    .buttonStyle(PrimaryButtonStyle())
            }
        }
        .frame(minHeight: Spacing.rowMinHeight)
        .padding(Spacing.medium)
        .modifier(PanelBackground())
    }
}

/// Drag the app straight into the Full Disk Access list.
struct DragTile: View {
    @Environment(\.colorScheme) private var scheme
    private let bundle = Bundle.main.bundleURL

    var body: some View {
        HStack(spacing: Spacing.row) {
            Image(nsImage: NSWorkspace.shared.icon(forFile: bundle.path))
                .resizable()
                .frame(width: 36, height: 36)
            VStack(alignment: .leading, spacing: Spacing.titleToMeta) {
                Text("Drag Hearsay into the list")
                    .font(Typography.rowTitleEmphasis)
                    .foregroundStyle(Palette.text(scheme))
                Text("Or click + in Settings, choose Hearsay in Applications, and switch it on.")
                    .font(Typography.meta)
                    .foregroundStyle(Palette.secondary(scheme))
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer()
            Image(systemName: "hand.draw")
                .foregroundStyle(Palette.tertiary(scheme))
        }
        .padding(Spacing.medium)
        .background(Radius.shape(Radius.panel).fill(Palette.accent(scheme).opacity(scheme == .dark ? 0.10 : 0.06)))
        .overlay(
            Radius.shape(Radius.panel)
                .strokeBorder(style: StrokeStyle(lineWidth: 1, dash: [5, 4]))
                .foregroundStyle(Palette.accent(scheme).opacity(0.5))
        )
        .contentShape(Rectangle())
        .onDrag { NSItemProvider(object: bundle as NSURL) }
        .transition(.move(edge: .top).combined(with: .opacity))
    }
}
