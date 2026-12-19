// Glimmer.app: a native macOS window for the Glimmer playground.
//
// It starts the local Glimmer server (`./glimmer app --no-open`) unless one is already running, shows the
// playground in a WKWebView, and stops the server (and the model it loaded) when you quit.
// Build: macos/build_app.sh   (only needs the Command Line Tools' swiftc; no Xcode project)

import AppKit
import ImageIO
import UniformTypeIdentifiers
import WebKit

let port = Int(ProcessInfo.processInfo.environment["GLIMMER_PORT"] ?? "") ?? 8765
let home = URL(string: "http://127.0.0.1:\(port)/")!

// MARK: - App

final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandler {
    var window: NSWindow!
    var webView: WKWebView!
    var overlay: NSStackView!
    var titleLabel: NSTextField!
    var detailLabel: NSTextField!
    var spinner: NSProgressIndicator!
    var retryButton: NSButton!
    var server: Process?
    var serverLog: URL?
    var quitting = false
    var signalSources: [DispatchSourceSignal] = []
    var memoryPanel: NSPanel?
    let memoryPanelKey = "GlimmerMemoryPanelOpen"

    func applicationDidFinishLaunching(_ notification: Notification) {
        // `kill <pid>` and Ctrl+C quit like ⌘Q does, so the server (and the model it loaded) is stopped too.
        for sig in [SIGTERM, SIGINT] {
            signal(sig, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: sig, queue: .main)
            // Via the run loop, not inside this main-queue block: terminate: waits (in a nested run loop) for a reply
            // that is itself queued on the main queue, which can't run until this block returns.
            source.setEventHandler { NSApp.perform(#selector(NSApplication.terminate(_:)), with: nil, afterDelay: 0) }
            source.resume()
            signalSources.append(source)
        }
        buildMenu()
        buildWindow()
        connect()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    // Stop the server we started (it unloads the model) before quitting.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        let again = quitting                           // a second ⌘Q while unloading quits at once (the server's
        quitting = true                                // watchdog still stops it); also keeps the memory panel's setting
        guard let server, server.isRunning, !again else { return .terminateNow }
        showStatus("Unloading the model…", detail: "", busy: true)
        server.terminate()
        DispatchQueue.global().async {
            let deadline = Date().addingTimeInterval(25)
            while server.isRunning && Date() < deadline { Thread.sleep(forTimeInterval: 0.1) }
            if server.isRunning { kill(server.processIdentifier, SIGKILL) }
            DispatchQueue.main.async { NSApp.reply(toApplicationShouldTerminate: true) }
        }
        return .terminateLater
    }

    // MARK: server

    func repoFolder() -> URL? {
        var candidates: [URL] = []
        if let path = Bundle.main.object(forInfoDictionaryKey: "GlimmerRepo") as? String, !path.isEmpty {
            candidates.append(URL(fileURLWithPath: path))
        }
        // Fallback: the app still sits where the build put it (<repo>/macos/build/Glimmer.app).
        candidates.append(Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent())
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0.appendingPathComponent("glimmer").path) }
    }

    func serverIsUp(_ done: @escaping (Bool) -> Void) {
        var req = URLRequest(url: home.appendingPathComponent("api/engine"))
        req.timeoutInterval = 1.5
        URLSession.shared.dataTask(with: req) { data, resp, _ in
            let ok = (resp as? HTTPURLResponse)?.statusCode == 200 && (data.map { String(decoding: $0, as: UTF8.self).contains("\"status\"") } ?? false)
            DispatchQueue.main.async { done(ok) }
        }.resume()
    }

    func connect() {
        showStatus("Starting Glimmer…", detail: "", busy: true)
        serverIsUp { up in
            if up { self.loadUI(); return }
            // Touch the repo folder off the main thread: the first launch can wait on macOS's
            // "access files in your Documents folder" prompt, and the window must stay responsive.
            DispatchQueue.global(qos: .userInitiated).async {
                let prepared = self.prepareLaunch()
                DispatchQueue.main.async {
                    switch prepared {
                    case .success(let (repo, log)): self.startServer(repo: repo, log: log)
                    case .failure(let problem): self.showError(problem.title, detail: problem.detail)
                    }
                }
            }
        }
    }

    struct LaunchProblem: Error { let title: String; let detail: String }

    func prepareLaunch() -> Result<(URL, URL?), LaunchProblem> {
        guard let repo = repoFolder() else {
            return .failure(LaunchProblem(title: "Can't find the Glimmer folder.",
                detail: "This app starts the server from the folder it was built in. Rebuild it there with:\n\n  ./glimmer mac"))
        }
        let logs = repo.appendingPathComponent("logs")
        try? FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true)
        let log = logs.appendingPathComponent("app-server.log")
        return .success((repo, FileManager.default.createFile(atPath: log.path, contents: nil) ? log : nil))
    }

    // Runs on the main thread: Process reports the child's exit through the run loop of the thread that launched it.
    func startServer(repo: URL, log: URL?) {
        let p = Process()
        p.executableURL = repo.appendingPathComponent("glimmer")
        p.arguments = ["app", "--no-open", "--port", String(port)]
        p.currentDirectoryURL = repo
        var env = ProcessInfo.processInfo.environment
        env["GLIMMER_PARENT_WATCH"] = "1"          // the server exits if this app goes away, even after a force quit
        p.environment = env
        if let log, let handle = try? FileHandle(forWritingTo: log) {
            p.standardOutput = handle
            p.standardError = handle
        }
        p.terminationHandler = { [weak self] proc in
            DispatchQueue.main.async {
                guard let self, !self.quitting, self.server === proc else { return }
                var detail = self.logTail()
                if detail.isEmpty || proc.terminationStatus == 126 {
                    detail = "macOS may have blocked access to the Glimmer folder. Allow it in System Settings › Privacy & Security › "
                        + "Files and Folders › Glimmer, then click Try Again.\n\n" + detail
                }
                self.showError("The Glimmer server stopped (exit code \(proc.terminationStatus)).", detail: detail)
            }
        }
        do {
            try p.run()
        } catch {
            showError("Couldn't start the Glimmer server.", detail: error.localizedDescription)
            return
        }
        server = p
        serverLog = log
        waitForServer(started: Date())
    }

    func waitForServer(started: Date) {
        serverIsUp { up in
            if up { self.loadUI(); return }
            guard let s = self.server, s.isRunning else { return }       // terminationHandler shows the error
            let waited = Date().timeIntervalSince(started)
            if waited > 120 {
                self.showError("The Glimmer server didn't start.", detail: self.logTail())
                return
            }
            if waited > 8 && self.detailLabel.isHidden {
                self.showStatus("Starting Glimmer…", detail: "This is taking longer than usual. If macOS asks whether Glimmer may "
                                + "access files in your Documents folder, click Allow.", busy: true)
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { self.waitForServer(started: started) }
        }
    }

    func logTail() -> String {
        guard let log = serverLog, let text = try? String(contentsOf: log, encoding: .utf8) else { return "" }
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false).suffix(14)
        return "From \(log.path):\n\n" + lines.joined(separator: "\n")
    }

    // MARK: UI

    func buildWindow() {
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1220, height: 840),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        window.title = "Glimmer"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.minSize = NSSize(width: 720, height: 520)
        window.backgroundColor = Self.background(dark: NSApp.effectiveAppearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua)
        window.setFrameAutosaveName("GlimmerMainWindow")
        if !window.setFrameUsingName("GlimmerMainWindow") { window.center() }
        window.delegate = self

        let config = WKWebViewConfiguration()
        config.websiteDataStore = .default()                     // keeps settings (localStorage) between launches
        let ucc = WKUserContentController()
        // Keep the window's title bar in step with the page's light/dark theme.
        let themeJS = """
        (function () {
          const send = () => window.webkit.messageHandlers.glimmer.postMessage({ theme: document.documentElement.dataset.theme || "" });
          new MutationObserver(send).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
          send();
        })();
        """
        ucc.addUserScript(WKUserScript(source: themeJS, injectionTime: .atDocumentEnd, forMainFrameOnly: true))
        ucc.add(self, name: "glimmer")
        config.userContentController = ucc

        webView = WKWebView(frame: .zero, configuration: config)
        webView.navigationDelegate = self
        webView.uiDelegate = self
        webView.allowsBackForwardNavigationGestures = false
        webView.isHidden = true
        webView.setValue(false, forKey: "drawsBackground")
        webView.translatesAutoresizingMaskIntoConstraints = false

        spinner = NSProgressIndicator()
        spinner.style = .spinning
        spinner.controlSize = .regular
        titleLabel = NSTextField(labelWithString: "")
        titleLabel.font = .systemFont(ofSize: 17, weight: .semibold)
        detailLabel = NSTextField(wrappingLabelWithString: "")
        detailLabel.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        detailLabel.textColor = .secondaryLabelColor
        detailLabel.isSelectable = true
        detailLabel.preferredMaxLayoutWidth = 620
        retryButton = NSButton(title: "Try Again", target: self, action: #selector(retry))
        retryButton.bezelStyle = .rounded
        let logsButton = NSButton(title: "Show Logs", target: self, action: #selector(showLogs))
        logsButton.bezelStyle = .rounded
        let buttons = NSStackView(views: [retryButton, logsButton])
        buttons.spacing = 10
        overlay = NSStackView(views: [spinner, titleLabel, detailLabel, buttons])
        overlay.orientation = .vertical
        overlay.alignment = .centerX
        overlay.spacing = 14
        overlay.translatesAutoresizingMaskIntoConstraints = false

        let root = NSView()
        root.addSubview(webView)
        root.addSubview(overlay)
        NSLayoutConstraint.activate([
            webView.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            webView.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            webView.topAnchor.constraint(equalTo: root.topAnchor),
            webView.bottomAnchor.constraint(equalTo: root.bottomAnchor),
            overlay.centerXAnchor.constraint(equalTo: root.centerXAnchor),
            overlay.centerYAnchor.constraint(equalTo: root.centerYAnchor),
            overlay.widthAnchor.constraint(lessThanOrEqualToConstant: 660),
        ])
        window.contentView = root
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    static func background(dark: Bool) -> NSColor {
        dark ? NSColor(srgbRed: 0x1c / 255, green: 0x1b / 255, blue: 0x19 / 255, alpha: 1)
             : NSColor(srgbRed: 0xf7 / 255, green: 0xf6 / 255, blue: 0xf2 / 255, alpha: 1)
    }

    func showStatus(_ title: String, detail: String, busy: Bool) {
        titleLabel.stringValue = title
        detailLabel.stringValue = detail
        detailLabel.isHidden = detail.isEmpty
        spinner.isHidden = !busy
        busy ? spinner.startAnimation(nil) : spinner.stopAnimation(nil)
        retryButton.superview?.isHidden = busy
        overlay.isHidden = false
        webView.isHidden = true
    }

    func showError(_ title: String, detail: String) { showStatus(title, detail: detail, busy: false) }

    func loadUI() {
        webView.load(URLRequest(url: home))
    }

    @objc func retry() {
        if let s = server, s.isRunning {
            s.terminationHandler = nil                 // replaced on purpose: don't report it as a crash
            s.terminate()
        }
        server = nil
        connect()
    }

    @objc func showLogs() {
        if let log = serverLog { NSWorkspace.shared.activateFileViewerSelecting([log]) }
        else if let repo = repoFolder() { NSWorkspace.shared.open(repo.appendingPathComponent("logs")) }
    }

    // MARK: menu actions (run in the page)

    func js(_ code: String) { webView.evaluateJavaScript(code, completionHandler: nil) }
    @objc func newChat() { js("window.glimmer && window.glimmer.newChat()") }
    @objc func openSettings() { js("window.glimmer && window.glimmer.openSettings()") }
    @objc func reloadPage() { if webView.isHidden { connect() } else { webView.reload() } }
    @objc func zoomIn() { webView.pageZoom = min(webView.pageZoom + 0.1, 2.0) }
    @objc func zoomOut() { webView.pageZoom = max(webView.pageZoom - 0.1, 0.6) }
    @objc func actualSize() { webView.pageZoom = 1.0 }
    @objc func openRepo() { if let repo = repoFolder() { NSWorkspace.shared.open(repo) } }

    func buildMenu() {
        let main = NSMenu()
        func add(_ title: String, _ items: [NSMenuItem]) -> NSMenu {
            let item = NSMenuItem()
            let menu = NSMenu(title: title)
            items.forEach(menu.addItem)
            item.submenu = menu
            main.addItem(item)
            return menu
        }
        func item(_ title: String, _ action: Selector?, _ key: String = "", _ mods: NSEvent.ModifierFlags = .command, target: AnyObject? = nil) -> NSMenuItem {
            let i = NSMenuItem(title: title, action: action, keyEquivalent: key)
            i.keyEquivalentModifierMask = mods
            i.target = target
            return i
        }
        _ = add("Glimmer", [
            item("About Glimmer", #selector(NSApplication.orderFrontStandardAboutPanel(_:))),
            .separator(),
            item("Settings…", #selector(openSettings), ",", target: self),
            item("Show Glimmer Folder", #selector(openRepo), target: self),
            .separator(),
            item("Hide Glimmer", #selector(NSApplication.hide(_:)), "h"),
            item("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option]),
            item("Show All", #selector(NSApplication.unhideAllApplications(_:))),
            .separator(),
            item("Quit Glimmer", #selector(NSApplication.terminate(_:)), "q"),
        ])
        _ = add("File", [
            item("New Chat", #selector(newChat), "n", target: self),
            .separator(),
            item("Close Window", #selector(NSWindow.performClose(_:)), "w"),
        ])
        _ = add("Edit", [
            item("Undo", Selector(("undo:")), "z"),
            item("Redo", Selector(("redo:")), "z", [.command, .shift]),
            .separator(),
            item("Cut", #selector(NSText.cut(_:)), "x"),
            item("Copy", #selector(NSText.copy(_:)), "c"),
            item("Paste", #selector(NSText.paste(_:)), "v"),
            item("Select All", #selector(NSText.selectAll(_:)), "a"),
        ])
        _ = add("View", [
            item("Reload", #selector(reloadPage), "r", target: self),
            .separator(),
            item("Actual Size", #selector(actualSize), "0", target: self),
            item("Zoom In", #selector(zoomIn), "+", target: self),
            item("Zoom Out", #selector(zoomOut), "-", target: self),
            .separator(),
            item("Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control]),
        ])
        let windowMenu = add("Window", [
            item("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"),
            item("Zoom", #selector(NSWindow.performZoom(_:))),
            .separator(),
            item("Memory Monitor", #selector(toggleMemoryPanel), "m", [.command, .option], target: self),
        ])
        NSApp.mainMenu = main
        NSApp.windowsMenu = windowMenu
    }

    // MARK: WebKit

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard webView === self.webView else { return }
        overlay.isHidden = true
        webView.isHidden = false
        window.makeFirstResponder(webView)
        if UserDefaults.standard.bool(forKey: memoryPanelKey), memoryPanel?.isVisible != true { toggleMemoryPanel() }
    }

    // MARK: floating memory monitor

    // A small always-on-top panel showing memory (the /mini page). It floats over every app and Space, never takes
    // focus, and stays visible when Glimmer is in the background: the point is to watch memory while you use other apps.
    @objc func toggleMemoryPanel() {
        if let panel = memoryPanel, panel.isVisible {
            panel.close()
            return
        }
        if memoryPanel == nil {
            let panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 300, height: 224),
                                styleMask: [.titled, .closable, .resizable, .utilityWindow, .nonactivatingPanel],
                                backing: .buffered, defer: false)
            panel.title = "Memory"
            panel.isFloatingPanel = true
            panel.level = .floating
            panel.hidesOnDeactivate = false
            panel.becomesKeyOnlyIfNeeded = true
            panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
            panel.isReleasedWhenClosed = false
            panel.minSize = NSSize(width: 240, height: 170)
            panel.delegate = self
            let config = WKWebViewConfiguration()
            config.websiteDataStore = .default()
            let view = WKWebView(frame: .zero, configuration: config)
            view.navigationDelegate = self
            view.load(URLRequest(url: home.appendingPathComponent("mini")))
            panel.contentView = view
            panel.setFrameAutosaveName("GlimmerMemoryPanel")
            if !panel.setFrameUsingName("GlimmerMemoryPanel"), let screen = NSScreen.main?.visibleFrame {
                panel.setFrameTopLeftPoint(NSPoint(x: screen.maxX - 320, y: screen.maxY - 20))
            }
            memoryPanel = panel
        }
        memoryPanel?.appearance = window.appearance
        memoryPanel?.orderFrontRegardless()
        UserDefaults.standard.set(true, forKey: memoryPanelKey)
    }

    func windowWillClose(_ notification: Notification) {
        if let panel = notification.object as? NSPanel, panel === memoryPanel, !quitting {
            UserDefaults.standard.set(false, forKey: memoryPanelKey)
        }
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        if webView === self.webView {
            DispatchQueue.main.asyncAfter(deadline: .now() + 1) { self.connect() }   // server restarting: try again
        } else {
            DispatchQueue.main.asyncAfter(deadline: .now() + 2) { webView.reload() }
        }
    }

    // Links to other sites open in the default browser; the playground itself stays in this window.
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        if let url = action.request.url, url.host != "127.0.0.1", url.host != "localhost",
           ["http", "https", "mailto"].contains(url.scheme ?? "") {
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.allow)
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for action: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url = action.request.url { NSWorkspace.shared.open(url) }
        return nil
    }

    // <input type="file"> (attach images)
    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [.image]
        panel.beginSheetModal(for: window) { completionHandler($0 == .OK ? panel.urls : nil) }
    }

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) {
        let alert = NSAlert()
        alert.messageText = message
        alert.beginSheetModal(for: window) { _ in completionHandler() }
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
        let alert = NSAlert()
        alert.messageText = message
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        alert.beginSheetModal(for: window) { completionHandler($0 == .alertFirstButtonReturn) }
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? [String: Any] else { return }
        if body["window"] as? String == "memory" { toggleMemoryPanel() }
        guard let theme = body["theme"] as? String else { return }
        let dark = theme == "dark"
        window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        window.backgroundColor = Self.background(dark: dark)
        memoryPanel?.appearance = window.appearance
        (memoryPanel?.contentView as? WKWebView)?.reload()
    }
}

// MARK: - App icon (drawn in code so the build needs no image tools)

func renderIcon(size: Int, to url: URL) -> Bool {
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    guard let ctx = CGContext(data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: 0, space: cs,
                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
    let k = CGFloat(size) / 1024
    ctx.scaleBy(x: k, y: k)
    ctx.translateBy(x: 0, y: 1024)
    ctx.scaleBy(x: 1, y: -1)                                   // draw in SVG-style coordinates (y down)
    func rgb(_ hex: UInt32, _ a: CGFloat = 1) -> CGColor {
        CGColor(srgbRed: CGFloat((hex >> 16) & 0xff) / 255, green: CGFloat((hex >> 8) & 0xff) / 255, blue: CGFloat(hex & 0xff) / 255, alpha: a)
    }
    // Rounded-square tile on the macOS icon grid (824 pt inside 1024).
    let tile = CGPath(roundedRect: CGRect(x: 100, y: 100, width: 824, height: 824), cornerWidth: 185, cornerHeight: 185, transform: nil)
    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: -10), blur: 28, color: rgb(0x000000, 0.28))
    ctx.addPath(tile)
    ctx.setFillColor(rgb(0xf6f3ec))
    ctx.fillPath()
    ctx.restoreGState()
    ctx.saveGState()
    ctx.addPath(tile)
    ctx.clip()
    let bg = CGGradient(colorsSpace: cs, colors: [rgb(0xfffdf8), rgb(0xebe5d8)] as CFArray, locations: [0, 1])!
    ctx.drawLinearGradient(bg, start: CGPoint(x: 512, y: 100), end: CGPoint(x: 512, y: 924), options: [])
    ctx.restoreGState()
    // The sparkle (same shapes as web/icon.svg, 64-unit grid).
    let star = CGMutablePath()
    func sparkle(_ cx: CGFloat, _ cy: CGFloat, _ rx: CGFloat, _ ry: CGFloat, _ pinch: CGFloat) {
        star.move(to: CGPoint(x: cx, y: cy - ry))
        star.addQuadCurve(to: CGPoint(x: cx + rx, y: cy), control: CGPoint(x: cx + rx * pinch, y: cy - ry * pinch))
        star.addQuadCurve(to: CGPoint(x: cx, y: cy + ry), control: CGPoint(x: cx + rx * pinch, y: cy + ry * pinch))
        star.addQuadCurve(to: CGPoint(x: cx - rx, y: cy), control: CGPoint(x: cx - rx * pinch, y: cy + ry * pinch))
        star.addQuadCurve(to: CGPoint(x: cx, y: cy - ry), control: CGPoint(x: cx - rx * pinch, y: cy - ry * pinch))
        star.closeSubpath()
    }
    sparkle(29, 33, 27, 27, 0.12)
    sparkle(50, 13, 10, 10, 0.13)
    ctx.saveGState()
    ctx.translateBy(x: 512 - 31 * 8.6, y: 512 - 31.5 * 8.6)
    ctx.scaleBy(x: 8.6, y: 8.6)
    ctx.addPath(star)
    ctx.clip()
    let g = CGGradient(colorsSpace: cs, colors: [rgb(0x7a69f5), rgb(0xb479d8), rgb(0xf4a63a)] as CFArray, locations: [0, 0.55, 1])!
    ctx.drawLinearGradient(g, start: CGPoint(x: 6, y: 6), end: CGPoint(x: 58, y: 60), options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
    ctx.restoreGState()
    guard let image = ctx.makeImage(),
          let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else { return false }
    CGImageDestinationAddImage(dest, image, nil)
    return CGImageDestinationFinalize(dest)
}

@main
struct GlimmerMain {
    static func main() {
        let args = CommandLine.arguments
        if args.count == 4, args[1] == "--render-icon", let size = Int(args[3]) {   // used by build_app.sh
            exit(renderIcon(size: size, to: URL(fileURLWithPath: args[2])) ? 0 : 1)
        }
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.setActivationPolicy(.regular)
        app.run()
    }
}
