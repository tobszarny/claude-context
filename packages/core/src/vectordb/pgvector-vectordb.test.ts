import { translateFilterToSql } from './pgvector-vectordb';

// Mirrors the escaping done by Context.deleteFileChunks.
const deleteFilter = (relativePath: string) =>
    `relativePath == "${relativePath.replace(/[\\"]/g, '\\$&')}"`;

describe('translateFilterToSql', () => {
    it('translates an equality filter', () => {
        expect(translateFilterToSql('relativePath == "src/a.ts"')).toBe(`"relativePath" = 'src/a.ts'`);
    });

    it('translates an in-list with single-quoted values', () => {
        expect(translateFilterToSql(`fileExtension in ['.ts', '.py']`)).toBe(`"fileExtension" IN ('.ts', '.py')`);
    });

    it('translates an in-list with double-quoted values', () => {
        expect(translateFilterToSql('id in ["a", "b"]')).toBe(`"id" IN ('a', 'b')`);
    });

    it('unescapes double quotes in a file path', () => {
        expect(translateFilterToSql(deleteFilter('a"b.ts'))).toBe(`"relativePath" = 'a"b.ts'`);
    });

    it('escapes single quotes in a file path', () => {
        expect(translateFilterToSql(deleteFilter("it's.ts"))).toBe(`"relativePath" = 'it''s.ts'`);
    });

    it('does not let a quote in a value terminate the literal', () => {
        expect(translateFilterToSql(deleteFilter(`x' OR '1'='1`))).toBe(`"relativePath" = 'x'' OR ''1''=''1'`);
    });

    it('keeps a single backslash per path separator for Windows paths', () => {
        expect(translateFilterToSql(deleteFilter('src\\a.ts'))).toBe(`"relativePath" = E'src\\\\a.ts'`);
    });

    it('keeps commas and brackets inside string values', () => {
        expect(translateFilterToSql(`relativePath in ["a,b.ts", "c]d.ts"]`)).toBe(`"relativePath" IN ('a,b.ts', 'c]d.ts')`);
    });

    it('translates boolean operators', () => {
        expect(translateFilterToSql(`fileExtension == ".ts" and startLine >= 10 || endLine != 3`))
            .toBe(`"fileExtension" = '.ts' AND "startLine" >= 10 OR "endLine" != 3`);
    });

    it('rejects an unterminated string literal', () => {
        expect(() => translateFilterToSql('relativePath == "abc')).toThrow(/Unterminated/);
    });

    it('rejects characters outside the supported grammar', () => {
        expect(() => translateFilterToSql('relativePath == "a"; DROP TABLE x')).toThrow(/Unsupported character/);
    });
});
