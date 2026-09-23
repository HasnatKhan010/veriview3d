/** Read the ASCII vertex portion of a PLY file. Binary PLY is rejected clearly. */
export function parseAsciiPly(source) {
  const marker = /end_header\r?\n/g;
  const match = marker.exec(source);
  if (!match || !source.startsWith("ply\n") && !source.startsWith("ply\r\n")) {
    throw new Error("This is not a valid PLY file.");
  }
  const header = source.slice(0, match.index).split(/\r?\n/);
  if (!header.includes("format ascii 1.0")) {
    throw new Error("This viewer accepts ASCII PLY only.");
  }
  const vertexLineIndex = header.findIndex((line) => /^element vertex \d+$/.test(line));
  if (vertexLineIndex < 0) throw new Error("PLY has no vertex section.");
  const count = Number(header[vertexLineIndex].split(" ")[2]);
  if (!Number.isSafeInteger(count) || count < 1 || count > 2_000_000) {
    throw new Error("PLY vertex count is unsupported.");
  }
  const properties = [];
  for (let index = vertexLineIndex + 1; index < header.length; index++) {
    if (header[index].startsWith("element ")) break;
    if (header[index].startsWith("property ")) {
      properties.push(header[index].split(/\s+/).at(-1));
    }
  }
  const columns = ["x", "y", "z"].map((name) => properties.indexOf(name));
  if (columns.some((index) => index < 0)) throw new Error("PLY needs x, y and z vertices.");
  const colors = ["red", "green", "blue"].map((name) => properties.indexOf(name));
  const supportColumn = properties.indexOf("support_count");
  const rows = source.slice(marker.lastIndex).split(/\r?\n/);
  if (rows.length < count) throw new Error("PLY ends before its declared vertices.");
  const xyz = new Float32Array(count * 3);
  const rgb = new Uint8Array(count * 3);
  const support = supportColumn >= 0 ? new Uint8Array(count) : null;
  for (let row = 0; row < count; row++) {
    const values = rows[row].trim().split(/\s+/).map(Number);
    if (values.length < properties.length || !columns.every((col) => Number.isFinite(values[col]))) {
      throw new Error(`Invalid vertex at row ${row + 1}.`);
    }
    for (let channel = 0; channel < 3; channel++) {
      xyz[row * 3 + channel] = values[columns[channel]];
      rgb[row * 3 + channel] = colors[channel] >= 0
        ? Math.max(0, Math.min(255, values[colors[channel]])) : 210;
    }
    if (support && (!Number.isInteger(values[supportColumn]) || values[supportColumn] < 0 || values[supportColumn] > 255)) {
      throw new Error(`Invalid support count at row ${row + 1}.`);
    }
    if (support) support[row] = values[supportColumn];
  }
  return { xyz, rgb, support, count };
}
