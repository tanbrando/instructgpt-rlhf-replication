/**
 * Blind Human Evaluation – Google Apps Script backend (Q5 / WP2.2)
 *
 * - Phục vụ trang chấm điểm (file HTML tên `index` trong cùng project).
 * - Mỗi thành viên có 1 tab riêng trong Google Sheet: quoc / nhat / tan.
 * - Mỗi lần chấm được ghi (upsert theo item_id) ngay vào tab của người đó.
 * - Tải từng tab về dạng CSV là dùng thẳng được cho:
 *     python src/human_eval_tools.py aggregate --key results/human_eval_key.json --raters quoc.csv nhat.csv tan.csv
 */

const MEMBERS = { quoc: 'Quốc', nhat: 'Nhật', tan: 'Tấn' };
const VALID_WINNERS = ['A', 'B', 'TIE', ''];
const HEADER = ['item_id', 'winner', 'notes', 'updated_at'];

function doGet() {
  return HtmlService.createHtmlOutputFromFile('index')
    .setTitle('Chấm mù – Blind Human Evaluation')
    .addMetaTag('viewport', 'width=device-width, initial-scale=1');
}

function sheetFor_(member) {
  if (!Object.prototype.hasOwnProperty.call(MEMBERS, member)) {
    throw new Error('Thành viên không hợp lệ: ' + member);
  }
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  let sh = ss.getSheetByName(member);
  if (!sh) {
    sh = ss.insertSheet(member);
    sh.getRange(1, 1, 1, HEADER.length).setValues([HEADER]);
    sh.setFrozenRows(1);
  }
  return sh;
}

/** Trả về bài đã chấm của 1 thành viên: { votes: {item_id: winner}, notes: {item_id: note} } */
function getProgress(member) {
  const sh = sheetFor_(member);
  const out = { votes: {}, notes: {} };
  const last = sh.getLastRow();
  if (last < 2) return out;
  const rows = sh.getRange(2, 1, last - 1, 3).getDisplayValues();
  rows.forEach(function (r) {
    const id = String(r[0] || '').trim();
    if (!id) return;
    if (r[1]) out.votes[id] = r[1];
    if (r[2]) out.notes[id] = r[2];
  });
  return out;
}

/** Chống công thức độc hại khi ghi chú bắt đầu bằng = + - @ */
function safeText_(s) {
  s = String(s == null ? '' : s).slice(0, 2000);
  return /^[=+\-@]/.test(s) ? "'" + s : s;
}

/** Ghi một loạt lượt chấm: ops = [{ item_id, winner, notes }] (upsert theo item_id) */
function saveItems(member, ops) {
  if (!Array.isArray(ops) || !ops.length) return { saved: 0 };
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const sh = sheetFor_(member);
    const last = sh.getLastRow();
    const rowById = {};
    if (last >= 2) {
      sh.getRange(2, 1, last - 1, 1).getDisplayValues().forEach(function (r, i) {
        const id = String(r[0] || '').trim();
        if (id) rowById[id] = i + 2;
      });
    }
    const now = new Date();
    const appendRows = [];
    ops.forEach(function (op) {
      const id = String((op && op.item_id) || '').trim();
      const winner = String((op && op.winner) || '').trim().toUpperCase();
      if (!/^HE_\d{4}$/.test(id)) throw new Error('item_id không hợp lệ: ' + id);
      if (VALID_WINNERS.indexOf(winner) < 0) throw new Error('winner không hợp lệ: ' + winner);
      const values = [id, winner, safeText_(op.notes), now];
      if (rowById[id]) {
        sh.getRange(rowById[id], 1, 1, HEADER.length).setValues([values]);
      } else {
        appendRows.push(values);
      }
    });
    if (appendRows.length) {
      sh.getRange(sh.getLastRow() + 1, 1, appendRows.length, HEADER.length).setValues(appendRows);
    }
    return { saved: ops.length };
  } finally {
    lock.releaseLock();
  }
}
