// Renders docs/images/setup-window{,-dark}.png from the real SetupView, offscreen.
//
//   out=$(mktemp -d); xcrun swiftc -parse-as-library -module-name Snap -framework Contacts \
//     -framework SwiftUI -lsqlite3 helper/Sources/{SetupView,Design,Export,ContactNames,ReadOnlySQLite}.swift \
//     scripts/render-setup-window.swift -o "$out/snap" && "$out/snap" docs/images dist/Hearsay.app/Contents/Resources/AppIcon.icns
//
// Build into a temporary folder: the renderer gives its own folder the app icon so the drag tile shows it.

import AppKit
import SwiftUI

@main
enum Snap {
    @MainActor static func main() {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        let out = CommandLine.arguments[1]
        let icon = NSImage(contentsOfFile: CommandLine.arguments[2])!
        app.applicationIconImage = icon
        NSWorkspace.shared.setIcon(icon, forFile: Bundle.main.bundleURL.path, options: [])
        app.activate(ignoringOtherApps: true)
        for (name, appearance) in [("setup-window", NSAppearance.Name.aqua), ("setup-window-dark", .darkAqua)] {
            let look = NSAppearance(named: appearance)!
            app.appearance = look
            let host = NSHostingView(rootView: SetupView().frame(width: 560).fixedSize().environment(\.controlActiveState, .key))
            host.appearance = look
            let size = host.fittingSize
            let window = NSWindow(contentRect: NSRect(origin: .zero, size: size),
                                  styleMask: [.titled, .fullSizeContentView], backing: .buffered, defer: false)
            window.titlebarAppearsTransparent = true
            window.titleVisibility = .hidden
            window.appearance = look
            window.contentView = host
            window.setFrameOrigin(NSPoint(x: -20000, y: -20000))
            window.makeKeyAndOrderFront(nil)
            window.layoutIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(1.5))
            let frame = window.contentView!.superview!
            let rep = frame.bitmapImageRepForCachingDisplay(in: frame.bounds)!
            frame.cacheDisplay(in: frame.bounds, to: rep)
            try! framed(rep).representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(out)/\(name).png"))
            print(name, rep.pixelsWide, rep.pixelsHigh)
        }
    }

    /// The window as macOS draws it: rounded corners, hairline border and a soft shadow.
    static func framed(_ rep: NSBitmapImageRep) -> NSBitmapImageRep {
        let w = CGFloat(rep.pixelsWide), h = CGFloat(rep.pixelsHigh), pad: CGFloat = 96, radius: CGFloat = 32
        let out = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(w + pad * 2), pixelsHigh: Int(h + pad * 2),
                                   bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                   colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: out)
        let rect = NSRect(x: pad, y: pad, width: w, height: h)
        let path = NSBezierPath(roundedRect: rect, xRadius: radius, yRadius: radius)
        let shadow = NSShadow()
        shadow.shadowColor = NSColor.black.withAlphaComponent(0.35)
        shadow.shadowBlurRadius = 60
        shadow.shadowOffset = NSSize(width: 0, height: -24)
        NSGraphicsContext.saveGraphicsState()
        shadow.set()
        NSColor.black.setFill()
        path.fill()
        NSGraphicsContext.restoreGraphicsState()
        NSGraphicsContext.saveGraphicsState()
        path.addClip()
        NSImage(cgImage: rep.cgImage!, size: rect.size).draw(in: rect)
        NSGraphicsContext.restoreGraphicsState()
        NSColor.gray.withAlphaComponent(0.35).setStroke()
        path.lineWidth = 2
        path.stroke()
        NSGraphicsContext.restoreGraphicsState()
        return out
    }
}
