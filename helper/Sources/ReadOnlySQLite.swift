import Foundation
import SQLite3

enum ReadOnlySQLiteError: Error, Equatable {
    case unavailable
    case setupFailed
    case prepareFailed
    case bindFailed
    case stepFailed(code: Int32)
}

/// A read-only SQLite connection enforcing read-only mode, `PRAGMA query_only=ON`,
/// `PRAGMA trusted_schema=OFF`, and a busy timeout in one place.
final class ReadOnlySQLite {
    static let defaultBusyTimeoutMilliseconds: Int32 = 1_000

    private let handle: OpaquePointer

    init(url: URL, busyTimeoutMilliseconds: Int32 = defaultBusyTimeoutMilliseconds) throws {
        var raw: OpaquePointer?
        guard sqlite3_open_v2(url.path, &raw, SQLITE_OPEN_READONLY, nil) == SQLITE_OK,
              let raw
        else {
            if let raw { sqlite3_close(raw) }
            throw ReadOnlySQLiteError.unavailable
        }
        guard sqlite3_exec(raw, "PRAGMA query_only=ON", nil, nil, nil) == SQLITE_OK,
              sqlite3_exec(raw, "PRAGMA trusted_schema=OFF", nil, nil, nil) == SQLITE_OK,
              sqlite3_busy_timeout(raw, busyTimeoutMilliseconds) == SQLITE_OK
        else {
            sqlite3_close(raw)
            throw ReadOnlySQLiteError.setupFailed
        }
        self.handle = raw
    }

    deinit {
        sqlite3_close(handle)
    }

    func prepare(_ sql: String) throws -> Statement {
        var raw: OpaquePointer?
        guard sqlite3_prepare_v2(handle, sql, -1, &raw, nil) == SQLITE_OK,
              let raw
        else {
            throw ReadOnlySQLiteError.prepareFailed
        }
        return Statement(database: self, handle: raw)
    }

    final class Statement {
        private let database: ReadOnlySQLite
        private let handle: OpaquePointer

        fileprivate init(database: ReadOnlySQLite, handle: OpaquePointer) {
            self.database = database
            self.handle = handle
        }

        deinit {
            sqlite3_finalize(handle)
        }

        func bindInt64(_ index: Int32, _ value: Int64) throws {
            guard sqlite3_bind_int64(handle, index, value) == SQLITE_OK else {
                throw ReadOnlySQLiteError.bindFailed
            }
        }

        func bindDouble(_ index: Int32, _ value: Double) throws {
            guard sqlite3_bind_double(handle, index, value) == SQLITE_OK else {
                throw ReadOnlySQLiteError.bindFailed
            }
        }

        func step() throws -> Bool {
            let result = sqlite3_step(handle)
            switch result {
            case SQLITE_ROW:
                return true
            case SQLITE_DONE:
                return false
            default:
                throw ReadOnlySQLiteError.stepFailed(code: result)
            }
        }

        func isNull(_ index: Int32) -> Bool {
            sqlite3_column_type(handle, index) == SQLITE_NULL
        }

        func int32(_ index: Int32) -> Int32 {
            sqlite3_column_int(handle, index)
        }

        func int64(_ index: Int32) -> Int64 {
            sqlite3_column_int64(handle, index)
        }

        func double(_ index: Int32) -> Double {
            sqlite3_column_double(handle, index)
        }

        func optionalString(_ index: Int32) -> String? {
            guard let value = sqlite3_column_text(handle, index) else { return nil }
            return String(cString: value)
        }

        func string(_ index: Int32) -> String {
            optionalString(index) ?? ""
        }

        func blob(_ index: Int32) -> Data? {
            guard let bytes = sqlite3_column_blob(handle, index) else { return nil }
            let count = Int(sqlite3_column_bytes(handle, index))
            guard count > 0 else { return nil }
            return Data(bytes: bytes, count: count)
        }
    }
}
