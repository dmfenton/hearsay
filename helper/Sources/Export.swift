import CryptoKit
import Foundation

/// Reads the last 30 days of Messages (iMessage and SMS) and WhatsApp, read-only, and writes
/// them to one owner-only file for the local model. No network, no writes to either app.
enum Export {
    static let windowDays = 30
    static let home = FileManager.default.homeDirectoryForCurrentUser
    static let messagesURL = home.appendingPathComponent("Library/Messages/chat.db")
    static let whatsappURL = home.appendingPathComponent(
        "Library/Group Containers/group.net.whatsapp.WhatsApp.shared/ChatStorage.sqlite")
    static var destination: URL {
        if let override = ProcessInfo.processInfo.environment["HEARSAY_HOME"] {
            return URL(fileURLWithPath: override).appendingPathComponent("texts.json")
        }
        return home.appendingPathComponent("Library/Application Support/Hearsay/texts.json")
    }

    struct Message: Encodable {
        let at: Date
        let from: String
        let text: String
    }

    struct Chat: Encodable {
        let id: String
        let service: String
        let name: String
        let known: Bool
        let messages: [Message]
    }

    struct Document: Encodable {
        let schema = 1
        let generatedAt: Date
        let windowDays: Int
        let sources: [String: String]
        let chats: [Chat]

        enum CodingKeys: String, CodingKey {
            case schema, generatedAt = "generated_at", windowDays = "window_days", sources, chats
        }
    }

    /// True when this process may read Messages (Full Disk Access granted to Hearsay).
    static func hasMessagesAccess() -> Bool {
        guard let database = try? ReadOnlySQLite(url: messagesURL),
              let statement = try? database.prepare("SELECT 1 FROM message LIMIT 1")
        else { return false }
        return (try? statement.step()) != nil
    }

    static func run(now: Date = Date()) throws {
        let since = now.addingTimeInterval(TimeInterval(-windowDays * 86_400))
        let names = ContactNames.live()
        var sources = ["contacts": names.available ? "ok" : "not_allowed"]
        var chats: [Chat] = []
        do {
            chats += try readMessages(since: since, names: names)
            sources["messages"] = "ok"
        } catch {
            sources["messages"] = hasMessagesAccess() ? "error" : "no_access"
        }
        if !FileManager.default.fileExists(atPath: whatsappURL.path) {
            sources["whatsapp"] = "not_installed"
        } else {
            do {
                chats += try readWhatsApp(since: since, names: names)
                sources["whatsapp"] = "ok"
            } catch {
                sources["whatsapp"] = "no_access"
            }
        }
        let document = Document(generatedAt: now, windowDays: windowDays, sources: sources, chats: chats)
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        try writePrivately(try encoder.encode(document), to: destination)
    }

    // MARK: Messages

    private static let appleEpoch: TimeInterval = 978_307_200

    private static let messagesQuery = """
    SELECT m.ROWID, COALESCE(c.guid, ''), m.date, m.is_from_me, m.text, m.attributedBody,
           COALESCE(h.id, ''), COALESCE(c.display_name, '')
    FROM message AS m
    LEFT JOIN chat_message_join AS cmj ON cmj.message_id = m.ROWID
    LEFT JOIN chat AS c ON c.ROWID = cmj.chat_id
    LEFT JOIN handle AS h ON h.ROWID = m.handle_id
    WHERE (CASE WHEN ABS(m.date) > 100000000000 THEN m.date / 1000000000 ELSE m.date END) >= ?
      AND COALESCE(m.item_type, 0) = 0
    ORDER BY m.date ASC, m.ROWID ASC
    """

    private struct Draft {
        var name = ""
        var known = false
        var messages: [Message] = []
    }

    private static func readMessages(since: Date, names: ContactNames) throws -> [Chat] {
        let database = try ReadOnlySQLite(url: messagesURL)
        let statement = try database.prepare(messagesQuery)
        try statement.bindInt64(1, Int64(since.timeIntervalSince1970 - appleEpoch))
        var drafts: [String: Draft] = [:]
        var order: [String] = []
        while try statement.step() {
            guard let text = messageText(statement) else { continue }
            let chatKey = statement.string(1).isEmpty ? "row:\(statement.int64(0))" : statement.string(1)
            let raw = statement.int64(2)
            let seconds = abs(raw) > 100_000_000_000 ? TimeInterval(raw) / 1_000_000_000 : TimeInterval(raw)
            let outgoing = statement.int32(3) != 0
            let sender = outgoing ? Name(label: "Me", known: true) : names.name(for: statement.string(6))
            if drafts[chatKey] == nil {
                order.append(chatKey)
                drafts[chatKey] = Draft(name: statement.string(7))
            }
            drafts[chatKey]?.known = drafts[chatKey]!.known || sender.known || !statement.string(7).isEmpty
            drafts[chatKey]?.messages.append(
                Message(at: Date(timeIntervalSince1970: seconds + appleEpoch), from: sender.label, text: text))
        }
        return order.compactMap { key in
            drafts[key].map {
                Chat(id: digest("imessage:" + key), service: "imessage", name: $0.name, known: $0.known,
                     messages: $0.messages)
            }
        }
    }

    private final class Unarchiver: NSUnarchiver {
        override var decodingFailurePolicy: NSCoder.DecodingFailurePolicy { .setErrorAndReturn }
    }

    /// The message's text: the plain column, or the archived attributed string newer macOS
    /// versions store instead. Nil for attachments, stickers and other non-text items.
    private static func messageText(_ statement: ReadOnlySQLite.Statement) -> String? {
        if let value = statement.optionalString(4), let text = readable(value) { return text }
        guard let data = statement.blob(5),
              let decoder = Unarchiver(forReadingWith: data),
              let object = decoder.decodeObject(), decoder.error == nil
        else { return nil }
        let decoded = (object as? NSAttributedString)?.string ?? (object as? String)
        return decoded.flatMap(readable)
    }

    private static func readable(_ value: String) -> String? {
        // U+FFFC is the placeholder for an attachment, not prose.
        let visible = value.replacingOccurrences(of: "\u{FFFC}", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return visible.isEmpty ? nil : visible
    }

    // MARK: WhatsApp

    private static let whatsappQuery = """
    SELECT c.ZCONTACTJID, c.ZPARTNERNAME, m.ZMESSAGEDATE, m.ZISFROMME, m.ZTEXT,
           COALESCE(g.ZMEMBERJID, m.ZFROMJID), COALESCE(NULLIF(g.ZCONTACTNAME, ''), m.ZPUSHNAME)
    FROM ZWAMESSAGE AS m
    LEFT JOIN ZWACHATSESSION AS c ON c.Z_PK = m.ZCHATSESSION
    LEFT JOIN ZWAGROUPMEMBER AS g ON g.Z_PK = m.ZGROUPMEMBER
    WHERE m.ZMESSAGEDATE >= ?
    ORDER BY m.ZMESSAGEDATE ASC, m.Z_PK ASC
    """

    private static func readWhatsApp(since: Date, names: ContactNames) throws -> [Chat] {
        let database = try ReadOnlySQLite(url: whatsappURL)
        let statement = try database.prepare(whatsappQuery)
        try statement.bindDouble(1, since.timeIntervalSinceReferenceDate)
        var drafts: [String: Draft] = [:]
        var order: [String] = []
        while try statement.step() {
            let jid = statement.string(0)
            let text = statement.string(4).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !jid.isEmpty, !text.isEmpty else { continue }
            let outgoing = statement.int32(3) == 1
            let sender = outgoing
                ? Name(label: "Me", known: true)
                : whatsappSender(jid: statement.string(5), label: statement.string(6), names: names)
            if drafts[jid] == nil {
                order.append(jid)
                drafts[jid] = Draft(name: statement.string(1))
            }
            drafts[jid]?.known = drafts[jid]!.known || sender.known || jid.hasSuffix("@g.us")
            drafts[jid]?.messages.append(
                Message(at: Date(timeIntervalSinceReferenceDate: statement.double(2)), from: sender.label,
                        text: text))
        }
        return order.compactMap { jid in
            drafts[jid].map {
                Chat(id: digest("whatsapp:" + jid), service: "whatsapp", name: $0.name, known: $0.known,
                     messages: $0.messages)
            }
        }
    }

    private static func whatsappSender(jid: String, label: String, names: ContactNames) -> Name {
        if jid.hasSuffix("@s.whatsapp.net") {
            let phone = String(jid.dropLast("@s.whatsapp.net".count))
            if !phone.isEmpty, phone.allSatisfy(\.isNumber) {
                let found = names.name(for: "+" + phone)
                if found.known { return found }
            }
        }
        let profile = label.trimmingCharacters(in: .whitespacesAndNewlines)
        return Name(label: profile.isEmpty ? "Unknown" : profile, known: false)
    }

    // MARK: Files

    static func digest(_ value: String) -> String {
        SHA256.hash(data: Data(value.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    /// Owner-only (0600) file in an owner-only (0700) folder, replaced atomically.
    static func writePrivately(_ data: Data, to destination: URL) throws {
        let folder = destination.deletingLastPathComponent()
        try FileManager.default.createDirectory(
            at: folder, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let temporary = folder.appendingPathComponent(".\(destination.lastPathComponent).\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: temporary) }
        let descriptor = open(temporary.path, O_WRONLY | O_CREAT | O_EXCL, mode_t(0o600))
        guard descriptor >= 0 else { throw CocoaError(.fileWriteNoPermission) }
        let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        try handle.write(contentsOf: data)
        try handle.close()
        guard rename(temporary.path, destination.path) == 0 else { throw CocoaError(.fileWriteUnknown) }
    }
}
