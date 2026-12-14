import Contacts
import Foundation

struct Name {
    let label: String
    /// A person in your contacts (or you). Chats with no known person that you never answered
    /// are almost always spam, and are left out of the model's view.
    let known: Bool
}

/// Names for phone numbers and email addresses, from Contacts when you allow it. Contacts is
/// read once per export into an index (a big group chat has hundreds of handles, and a
/// Contacts fetch per handle took 10 to 30 seconds); a handle that matches more than one
/// contact keeps the number.
final class ContactNames {
    let available: Bool
    private var cache: [String: Name] = [:]
    private var index: [String: Set<String>]?
    private var labels: [String: String] = [:]

    private init(available: Bool) {
        self.available = available
    }

    static func live() -> ContactNames {
        ContactNames(available: CNContactStore.authorizationStatus(for: .contacts) == .authorized)
    }

    func name(for handle: String) -> Name {
        let value = handle.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !value.isEmpty else { return Name(label: "Unknown", known: false) }
        if let cached = cache[value] { return cached }
        let found = lookup(value) ?? Name(label: value, known: false)
        cache[value] = found
        return found
    }

    /// Lookup keys for a handle: a lowercased email, or a phone number's digits plus its last
    /// ten digits (so "+1 (555) 123-4567" and "555-123-4567" meet).
    static func keys(_ value: String) -> [String] {
        if value.contains("@") { return ["e:" + value.lowercased()] }
        guard value.contains(where: \.isNumber),
              value.allSatisfy({ "+0123456789 ()-.".contains($0) }) else { return [] }
        let digits = value.filter(\.isNumber)
        guard digits.count >= 4 else { return [] }
        return digits.count > 10 ? ["p:" + digits, "p:" + String(digits.suffix(10))] : ["p:" + digits]
    }

    private func lookup(_ value: String) -> Name? {
        guard available else { return nil }
        let index = self.index ?? build()
        for key in Self.keys(value) {
            guard let people = index[key] else { continue }
            guard people.count == 1, let id = people.first, let label = labels[id] else { return nil }
            return Name(label: label, known: true)
        }
        return nil
    }

    private func build() -> [String: Set<String>] {
        var built: [String: Set<String>] = [:]
        let request = CNContactFetchRequest(keysToFetch: [
            CNContactFormatter.descriptorForRequiredKeys(for: .fullName),
            CNContactOrganizationNameKey as CNKeyDescriptor,
            CNContactPhoneNumbersKey as CNKeyDescriptor,
            CNContactEmailAddressesKey as CNKeyDescriptor,
        ])
        request.unifyResults = true
        try? CNContactStore().enumerateContacts(with: request) { contact, _ in
            let full = CNContactFormatter.string(from: contact, style: .fullName) ?? ""
            let label = full.isEmpty ? contact.organizationName : full
            guard !label.isEmpty else { return }
            self.labels[contact.identifier] = label
            let handles = contact.phoneNumbers.map(\.value.stringValue)
                + contact.emailAddresses.map { $0.value as String }
            for handle in handles {
                for key in Self.keys(handle) {
                    built[key, default: []].insert(contact.identifier)
                }
            }
        }
        index = built
        return built
    }

    static func request() async -> Bool {
        (try? await CNContactStore().requestAccess(for: .contacts)) ?? false
    }
}
