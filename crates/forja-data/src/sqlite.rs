//! Datasets in SQLite files, for those that do not fit in memory. The system's SQLite is loaded
//! at run time (`FORJA_SQLITE_LIB` names another).
//!
//! A table is a split; its `row_id` column numbers the rows from 1. It either holds a column per
//! field, or `row_id` and an `item` blob in MessagePack, which is what [`SqliteWriter::write`]
//! makes and what Burn's `SqliteDatasetWriter` makes.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::row::{Cell, from_cell};
use crate::{Dataset, Error, Result};

type Db = *mut c_void;
type Stmt = *mut c_void;
type Destructor = isize;

const OK: c_int = 0;
const ROW: c_int = 100;
const DONE: c_int = 101;
const OPEN_READONLY: c_int = 1;
const OPEN_READWRITE: c_int = 2;
const OPEN_CREATE: c_int = 4;
const OPEN_NOMUTEX: c_int = 0x8000;
const INTEGER: c_int = 1;
const FLOAT: c_int = 2;
const TEXT: c_int = 3;
const BLOB: c_int = 4;
/// Makes SQLite copy bound values.
const TRANSIENT: Destructor = -1;

/// The declared type of a column holding lists or maps as JSON.
const JSON: &str = "json";

macro_rules! api {
    ($($name:ident: fn($($arg:ty),*) -> $ret:ty;)*) => {
        struct Api {
            $($name: unsafe extern "C" fn($($arg),*) -> $ret,)*
            _library: libloading::Library,
        }

        impl Api {
            fn load(library: libloading::Library) -> std::result::Result<Api, libloading::Error> {
                // SAFETY: the signatures are those of sqlite3.h.
                unsafe {
                    Ok(Api {
                        $($name: *library.get(concat!("sqlite3_", stringify!($name)).as_bytes())?,)*
                        _library: library,
                    })
                }
            }
        }
    };
}

api! {
    open_v2: fn(*const c_char, *mut Db, c_int, *const c_char) -> c_int;
    close_v2: fn(Db) -> c_int;
    errmsg: fn(Db) -> *const c_char;
    busy_timeout: fn(Db, c_int) -> c_int;
    prepare_v2: fn(Db, *const c_char, c_int, *mut Stmt, *mut *const c_char) -> c_int;
    step: fn(Stmt) -> c_int;
    reset: fn(Stmt) -> c_int;
    finalize: fn(Stmt) -> c_int;
    bind_int64: fn(Stmt, c_int, i64) -> c_int;
    bind_double: fn(Stmt, c_int, f64) -> c_int;
    bind_text: fn(Stmt, c_int, *const c_char, c_int, Destructor) -> c_int;
    bind_blob: fn(Stmt, c_int, *const c_void, c_int, Destructor) -> c_int;
    bind_null: fn(Stmt, c_int) -> c_int;
    column_count: fn(Stmt) -> c_int;
    column_name: fn(Stmt, c_int) -> *const c_char;
    column_decltype: fn(Stmt, c_int) -> *const c_char;
    column_type: fn(Stmt, c_int) -> c_int;
    column_int64: fn(Stmt, c_int) -> i64;
    column_double: fn(Stmt, c_int) -> f64;
    column_text: fn(Stmt, c_int) -> *const u8;
    column_blob: fn(Stmt, c_int) -> *const c_void;
    column_bytes: fn(Stmt, c_int) -> c_int;
}

fn api() -> Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    let loaded = API.get_or_init(|| {
        let names: &[&str] = if cfg!(windows) {
            &["sqlite3.dll", "winsqlite3.dll"]
        } else if cfg!(target_vendor = "apple") {
            &["libsqlite3.dylib"]
        } else {
            &["libsqlite3.so.0", "libsqlite3.so"]
        };
        let chosen = std::env::var("FORJA_SQLITE_LIB").ok();
        let names: Vec<&str> = match &chosen {
            Some(path) => vec![path],
            None => names.to_vec(),
        };
        // SAFETY: loading SQLite runs no code that needs care.
        let library = names
            .iter()
            .find_map(|&n| unsafe { libloading::Library::new(n) }.ok());
        let library = library.ok_or_else(|| format!("no SQLite library among {names:?}"))?;
        Api::load(library).map_err(|e| e.to_string())
    });
    loaded.as_ref().map_err(|e| Error::Sql(e.clone()))
}

/// Quotes a table or column name.
fn quote(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

fn length(len: usize) -> Result<c_int> {
    c_int::try_from(len).map_err(|_| Error::Sql("a value over 2 GiB".into()))
}

struct Connection {
    api: &'static Api,
    db: Db,
}

// SAFETY: a connection is used by one thread at a time (it is owned, or behind a mutex).
unsafe impl Send for Connection {}

impl Drop for Connection {
    fn drop(&mut self) {
        // SAFETY: opened by `open`; statements borrow the connection, so none is left.
        unsafe { (self.api.close_v2)(self.db) };
    }
}

impl Connection {
    fn open(path: &Path, flags: c_int) -> Result<Connection> {
        let api = api()?;
        let name = path
            .to_str()
            .and_then(|p| CString::new(p).ok())
            .ok_or_else(|| Error::Sql(format!("unusable path {}", path.display())))?;
        let mut db = std::ptr::null_mut();
        // SAFETY: `name` outlives the call and `db` is a valid out pointer.
        let code = unsafe {
            (api.open_v2)(
                name.as_ptr(),
                &mut db,
                flags | OPEN_NOMUTEX,
                std::ptr::null(),
            )
        };
        // Even a failed open returns a handle to read the error from and close.
        let connection = Connection { api, db };
        match code {
            OK => {
                // SAFETY: an open handle.
                unsafe { (api.busy_timeout)(db, 10_000) };
                Ok(connection)
            }
            _ => Err(Error::Sql(format!(
                "cannot open {}: {}",
                path.display(),
                connection.message()
            ))),
        }
    }

    fn message(&self) -> String {
        // SAFETY: errmsg returns a NUL-terminated string valid until the next call.
        unsafe { CStr::from_ptr((self.api.errmsg)(self.db)) }
            .to_string_lossy()
            .into_owned()
    }

    fn check(&self, code: c_int) -> Result<()> {
        match code {
            OK => Ok(()),
            _ => Err(Error::Sql(self.message())),
        }
    }

    fn prepare(&self, sql: &str) -> Result<Statement<'_>> {
        let text = CString::new(sql).map_err(|_| Error::Sql("NUL in a statement".into()))?;
        let mut stmt = std::ptr::null_mut();
        // SAFETY: valid handle, string and out pointer.
        let code = unsafe {
            (self.api.prepare_v2)(self.db, text.as_ptr(), -1, &mut stmt, std::ptr::null_mut())
        };
        self.check(code)?;
        Ok(Statement {
            connection: self,
            stmt,
        })
    }

    fn execute(&self, sql: &str) -> Result<()> {
        let mut statement = self.prepare(sql)?;
        while statement.step()? {}
        Ok(())
    }
}

struct Statement<'a> {
    connection: &'a Connection,
    stmt: Stmt,
}

impl Drop for Statement<'_> {
    fn drop(&mut self) {
        // SAFETY: prepared by `prepare`, finalized once.
        unsafe { (self.connection.api.finalize)(self.stmt) };
    }
}

impl Statement<'_> {
    /// Whether there is a row.
    fn step(&mut self) -> Result<bool> {
        // SAFETY: a live statement.
        match unsafe { (self.connection.api.step)(self.stmt) } {
            ROW => Ok(true),
            DONE => Ok(false),
            _ => Err(Error::Sql(self.connection.message())),
        }
    }

    fn reset(&mut self) {
        // SAFETY: a live statement. Its error is the one `step` already returned.
        unsafe { (self.connection.api.reset)(self.stmt) };
    }

    /// Binds parameter `i`, counted from 1.
    fn bind(&mut self, i: c_int, cell: &Cell) -> Result<()> {
        let (api, stmt) = (self.connection.api, self.stmt);
        let json;
        let cell = match cell {
            Cell::List(_) | Cell::Map(_) => {
                json = Cell::Text(cell.to_json().to_string());
                &json
            }
            other => other,
        };
        // SAFETY: a live statement; TRANSIENT makes SQLite copy the bytes before returning.
        let code = unsafe {
            match cell {
                Cell::Null => (api.bind_null)(stmt, i),
                Cell::Bool(b) => (api.bind_int64)(stmt, i, (*b).into()),
                Cell::Int(v) => (api.bind_int64)(stmt, i, *v),
                Cell::UInt(v) => {
                    let v = i64::try_from(*v)
                        .map_err(|_| Error::Sql(format!("{v} does not fit SQLite's integers")))?;
                    (api.bind_int64)(stmt, i, v)
                }
                Cell::Float(v) => (api.bind_double)(stmt, i, *v),
                Cell::Text(s) => {
                    let len = length(s.len())?;
                    (api.bind_text)(stmt, i, s.as_ptr().cast(), len, TRANSIENT)
                }
                Cell::Bytes(b) => {
                    let len = length(b.len())?;
                    (api.bind_blob)(stmt, i, b.as_ptr().cast(), len, TRANSIENT)
                }
                Cell::List(_) | Cell::Map(_) => unreachable!("turned into text above"),
            }
        };
        self.connection.check(code)
    }

    fn name(&self, i: c_int) -> String {
        // SAFETY: a column of a live statement.
        unsafe { CStr::from_ptr((self.connection.api.column_name)(self.stmt, i)) }
            .to_string_lossy()
            .into_owned()
    }

    fn declared(&self, i: c_int) -> String {
        // SAFETY: a column of a live statement; null for an expression.
        let p = unsafe { (self.connection.api.column_decltype)(self.stmt, i) };
        match p.is_null() {
            true => String::new(),
            // SAFETY: a NUL-terminated string.
            false => unsafe { CStr::from_ptr(p) }
                .to_string_lossy()
                .to_ascii_lowercase(),
        }
    }

    fn columns(&self) -> c_int {
        // SAFETY: a live statement.
        unsafe { (self.connection.api.column_count)(self.stmt) }
    }

    /// Column `i` of the current row.
    fn cell(&self, i: c_int) -> Result<Cell> {
        let (api, stmt) = (self.connection.api, self.stmt);
        // SAFETY: `step` returned a row; the pointers are read before the next call, and
        // `column_bytes` is asked after `column_text` or `column_blob`, as SQLite requires.
        unsafe {
            let bytes = |p: *const u8| match p.is_null() {
                true => &[][..],
                false => std::slice::from_raw_parts(p, (api.column_bytes)(stmt, i) as usize),
            };
            Ok(match (api.column_type)(stmt, i) {
                INTEGER => Cell::Int((api.column_int64)(stmt, i)),
                FLOAT => Cell::Float((api.column_double)(stmt, i)),
                TEXT => {
                    let p = (api.column_text)(stmt, i);
                    Cell::Text(String::from_utf8_lossy(bytes(p)).into_owned())
                }
                BLOB => {
                    let p = (api.column_blob)(stmt, i);
                    Cell::Bytes(bytes(p.cast()).to_vec())
                }
                _ => Cell::Null,
            })
        }
    }
}

/// A split of a SQLite file.
pub struct SqliteDataset<I> {
    path: PathBuf,
    /// Idle connections; each reading thread takes one.
    connections: Mutex<Vec<Connection>>,
    query: String,
    len: usize,
    /// The rows are MessagePack blobs, not columns.
    packed: bool,
    item: PhantomData<fn() -> I>,
}

impl<I: DeserializeOwned> SqliteDataset<I> {
    /// Opens the table `split` of a file, only to read. An error if there is no such table.
    pub fn open(path: impl AsRef<Path>, split: &str) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let connection = Connection::open(&path, OPEN_READONLY)?;
        let table = quote(split);
        let (packed, query) = {
            let all = connection.prepare(&format!("select * from {table}"))?;
            let packed = all.columns() == 2
                && all.name(0).eq_ignore_ascii_case("row_id")
                && all.name(1).eq_ignore_ascii_case("item")
                && all.declared(1) == "blob";
            let what = if packed { "item" } else { "*" };
            (
                packed,
                format!("select {what} from {table} where row_id = ?"),
            )
        };
        let len = {
            let mut max = connection.prepare(&format!("select max(row_id) from {table}"))?;
            max.step()?;
            match max.cell(0)? {
                Cell::Null => 0,
                Cell::Int(n) if n >= 0 => n as usize,
                _ => {
                    return Err(Error::Sql(
                        "row_id must hold the positive numbers of the rows".into(),
                    ));
                }
            }
        };
        Ok(SqliteDataset {
            path,
            connections: Mutex::new(vec![connection]),
            query,
            len,
            packed,
            item: PhantomData,
        })
    }

    fn pool(&self) -> std::sync::MutexGuard<'_, Vec<Connection>> {
        self.connections
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn read(&self, connection: &Connection, indices: &[usize]) -> Result<Vec<I>> {
        let mut statement = connection.prepare(&self.query)?;
        indices
            .iter()
            .map(|&index| {
                self.check_len(index)?;
                statement.reset();
                statement.bind(1, &Cell::Int(index as i64 + 1))?;
                if !statement.step()? {
                    return Err(Error::Sql(format!(
                        "no row with row_id {}: they must be consecutive from 1",
                        index + 1
                    )));
                }
                if self.packed {
                    return match statement.cell(0)? {
                        Cell::Bytes(blob) => {
                            rmp_serde::from_slice(&blob).map_err(|e| Error::Format(e.to_string()))
                        }
                        _ => Err(Error::Sql("the item column must hold blobs".into())),
                    };
                }
                let row = (0..statement.columns()).map(|i| {
                    let cell = match statement.cell(i)? {
                        Cell::Text(s) if statement.declared(i) == JSON => {
                            Cell::from_json(serde_json::from_str(&s)?)
                        }
                        cell => cell,
                    };
                    Ok((statement.name(i), cell))
                });
                from_cell(Cell::Map(row.collect::<Result<_>>()?))
            })
            .collect()
    }

    fn check_len(&self, index: usize) -> Result<()> {
        match index < self.len {
            true => Ok(()),
            false => Err(Error::OutOfBounds {
                index,
                len: self.len,
            }),
        }
    }
}

impl<I: DeserializeOwned> Dataset for SqliteDataset<I> {
    type Item = I;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<I> {
        let mut items = self.get_many(&[index])?;
        Ok(items.pop().expect("one index"))
    }

    fn get_many(&self, indices: &[usize]) -> Result<Vec<I>> {
        let idle = self.pool().pop();
        let connection = match idle {
            Some(c) => c,
            None => Connection::open(&self.path, OPEN_READONLY)?,
        };
        let items = self.read(&connection, indices);
        self.pool().push(connection);
        items
    }
}

/// Writes a SQLite file. It is built under another name and takes its own in [`Self::finish`].
pub struct SqliteWriter {
    connection: Option<Connection>,
    path: PathBuf,
    part: PathBuf,
    /// Rows of each table.
    rows: Vec<(String, usize)>,
}

impl SqliteWriter {
    /// Fails if `path` exists and `overwrite` is false.
    pub fn create(path: impl AsRef<Path>, overwrite: bool) -> Result<SqliteWriter> {
        let path = path.as_ref().to_path_buf();
        if !overwrite && path.exists() {
            return Err(Error::Sql(format!("{} exists", path.display())));
        }
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let mut part = path.clone().into_os_string();
        part.push(format!(".tmp-{}", std::process::id()));
        let part = PathBuf::from(part);
        let _ = std::fs::remove_file(&part);
        let connection = Connection::open(&part, OPEN_READWRITE | OPEN_CREATE)?;
        connection.execute("begin")?;
        Ok(SqliteWriter {
            connection: Some(connection),
            path,
            part,
            rows: Vec::new(),
        })
    }

    fn connection(&self) -> &Connection {
        self.connection.as_ref().expect("open until finish")
    }

    /// The position of `split` in `rows`, creating its table if it is new.
    fn table(&mut self, split: &str, columns: &str) -> Result<usize> {
        if let Some(i) = self.rows.iter().position(|(s, _)| s == split) {
            return Ok(i);
        }
        self.connection().execute(&format!(
            "create table {} (row_id integer primary key, {columns})",
            quote(split)
        ))?;
        self.rows.push((split.to_string(), 0));
        Ok(self.rows.len() - 1)
    }

    fn insert(&mut self, table: usize, names: &str, values: &[&Cell]) -> Result<usize> {
        let (split, index) = (quote(&self.rows[table].0), self.rows[table].1);
        let marks = vec!["?"; values.len() + 1].join(", ");
        let mut statement = self.connection().prepare(&format!(
            "insert into {split} (row_id, {names}) values ({marks})"
        ))?;
        statement.bind(1, &Cell::Int(index as i64 + 1))?;
        for (i, value) in values.iter().enumerate() {
            statement.bind(i as c_int + 2, value)?;
        }
        statement.step()?;
        drop(statement);
        self.rows[table].1 += 1;
        Ok(index)
    }

    /// Appends an item to `split` as a MessagePack blob and returns its index.
    pub fn write(&mut self, split: &str, item: &impl Serialize) -> Result<usize> {
        let blob = rmp_serde::to_vec(item).map_err(|e| Error::Format(e.to_string()))?;
        let table = self.table(split, "item blob not null")?;
        self.insert(table, "item", &[&Cell::Bytes(blob)])
    }

    /// Appends a row of named columns. The first row of a split sets its columns; a column whose
    /// first value is a list or a map is stored as JSON.
    pub fn write_row(&mut self, split: &str, row: &[(String, Cell)]) -> Result<usize> {
        let columns: Vec<String> = row
            .iter()
            .map(|(name, cell)| {
                let declared = match cell {
                    Cell::List(_) | Cell::Map(_) => JSON,
                    // No declared type: each value keeps its own.
                    _ => "",
                };
                format!("{} {declared}", quote(name))
            })
            .collect();
        let table = self.table(split, &columns.join(", "))?;
        let names: Vec<String> = row.iter().map(|(n, _)| quote(n)).collect();
        let values: Vec<&Cell> = row.iter().map(|(_, c)| c).collect();
        self.insert(table, &names.join(", "), &values)
    }

    /// Commits and gives the file its name.
    pub fn finish(mut self) -> Result<()> {
        self.connection().execute("commit")?;
        self.connection = None;
        std::fs::rename(&self.part, &self.path)?;
        Ok(())
    }
}

impl Drop for SqliteWriter {
    fn drop(&mut self) {
        self.connection = None;
        // Gone already after `finish`.
        let _ = std::fs::remove_file(&self.part);
    }
}
