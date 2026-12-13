import Contacts
import Foundation

struct Name {
    let label: String
    /// A person in your contacts (or you). Chats with no known person that you never answered
    /// are almost always spam, and are left out of the model's view.
    let known: Bool
}

/// Names for phone numbers and email addresses, from Contacts when you allow it. Contacts
/// decides which number formats are the same person; an ambiguous match keeps the number.
final class ContactNames {
    let available: Bool
    private let store = CNContactStore()
    private var cache: [String: Name] = [:]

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

    private func lookup(_ value: String) -> Name? {
        guard available else { return nil }
        let request = CNContactFetchRequest(keysToFetch: [
            CNContactFormatter.descriptorForRequiredKeys(for: .fullName),
            CNContactOrganizationNameKey as CNKeyDescriptor,
        ])
        request.unifyResults = true
        if value.contains("@") {
            request.predicate = CNContact.predicateForContacts(matchingEmailAddress: value.lowercased())
        } else if value.contains(where: \.isNumber),
                  value.allSatisfy({ "+0123456789 ()-.".contains($0) }) {
            request.predicate = CNContact.predicateForContacts(
                matching: CNPhoneNumber(stringValue: value.filter { $0.isNumber || $0 == "+" }))
        } else {
            return nil
        }
        var matches: [CNContact] = []
        try? store.enumerateContacts(with: request) { contact, _ in matches.append(contact) }
        guard matches.count == 1 else { return nil }
        let contact = matches[0]
        let full = CNContactFormatter.string(from: contact, style: .fullName) ?? ""
        let label = full.isEmpty ? contact.organizationName : full
        return label.isEmpty ? nil : Name(label: label, known: true)
    }

    static func request() async -> Bool {
        (try? await CNContactStore().requestAccess(for: .contacts)) ?? false
    }
}
