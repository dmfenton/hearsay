import SwiftUI

// The design tokens Hearsay's window uses: the roles and scales of FentonDesignSystem 1.4.0
// (type, spacing, concentric radii, motion, press style, card shadow) and its warm paper and
// forest palette, copied here so the open-source helper builds on its own.

enum Palette {
    static func accent(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.561, green: 0.741, blue: 0.482) : Color(red: 0.173, green: 0.384, blue: 0.255)
    }
    static func accentPressed(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.424, green: 0.604, blue: 0.353) : Color(red: 0.102, green: 0.251, blue: 0.169)
    }
    static func onAccent(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.067, green: 0.125, blue: 0.059) : .white
    }
    static func surface(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.078, green: 0.074, blue: 0.067) : Color(red: 0.965, green: 0.961, blue: 0.945)
    }
    static func elevated(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.125, green: 0.119, blue: 0.110) : Color(red: 0.996, green: 0.992, blue: 0.980)
    }
    static func subtle(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.176, green: 0.168, blue: 0.153) : Color(red: 0.918, green: 0.914, blue: 0.890)
    }
    static func text(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.937, green: 0.929, blue: 0.902) : Color(red: 0.102, green: 0.106, blue: 0.094)
    }
    static func secondary(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.722, green: 0.706, blue: 0.663) : Color(red: 0.373, green: 0.369, blue: 0.337)
    }
    static func tertiary(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.612, green: 0.592, blue: 0.553) : Color(red: 0.416, green: 0.400, blue: 0.365)
    }
    static func divider(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color(red: 0.216, green: 0.206, blue: 0.188) : Color(red: 0.867, green: 0.859, blue: 0.831)
    }
}

enum Spacing {
    static let extraSmall: CGFloat = 4
    static let small: CGFloat = 8
    static let titleToMeta: CGFloat = 3
    static let row: CGFloat = 12
    static let medium: CGFloat = 16
    static let section: CGFloat = 24
    static let pageMargin: CGFloat = 24
    static let extraLarge: CGFloat = 40
    static let rowMinHeight: CGFloat = 52
}

enum Radius {
    /// Mac panels; an inner shape takes its container's radius minus the inset between them.
    static let panel: CGFloat = 14
    static let inner: CGFloat = 8
    static func shape(_ radius: CGFloat) -> RoundedRectangle {
        RoundedRectangle(cornerRadius: radius, style: .continuous)
    }
}

enum Typography {
    static let mastheadTitle = Font.system(.title, design: .serif, weight: .bold)
    static let pageSubtitle = Font.system(.subheadline, design: .rounded)
    static let sectionLabel = Font.system(.caption, design: .rounded, weight: .semibold)
    static let rowTitleEmphasis = Font.system(.body, weight: .semibold)
    static let meta = Font.system(.footnote, design: .rounded)
    static let action = Font.system(.subheadline, design: .rounded, weight: .semibold)
    static let sectionTracking: CGFloat = 0.8
}

enum Motion {
    static var layout: Animation { .snappy(duration: 0.32, extraBounce: 0.04) }
    static var pop: Animation { .spring(duration: 0.35, bounce: 0.4) }
    static var appear: Animation { .smooth(duration: 0.4) }
    static let pressScale: CGFloat = 0.97
}

/// A capsule button in the accent that gives under the pointer.
struct PrimaryButtonStyle: ButtonStyle {
    @Environment(\.colorScheme) private var scheme

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(Typography.action)
            .foregroundStyle(Palette.onAccent(scheme))
            .padding(.horizontal, Spacing.medium)
            .padding(.vertical, Spacing.small)
            .background(
                configuration.isPressed ? Palette.accentPressed(scheme) : Palette.accent(scheme),
                in: Capsule())
            .scaleEffect(configuration.isPressed ? Motion.pressScale : 1)
            .animation(Motion.layout, value: configuration.isPressed)
    }
}

/// The panel surface: elevated fill, hairline edge, one soft shadow in light mode only.
struct PanelBackground: ViewModifier {
    @Environment(\.colorScheme) private var scheme
    var radius: CGFloat = Radius.panel

    func body(content: Content) -> some View {
        content
            .background(Radius.shape(radius).fill(Palette.elevated(scheme)))
            .overlay(Radius.shape(radius).strokeBorder(Palette.divider(scheme), lineWidth: 0.5))
            .shadow(color: .black.opacity(scheme == .dark ? 0 : 0.04), radius: 16, x: 0, y: 4)
    }
}
