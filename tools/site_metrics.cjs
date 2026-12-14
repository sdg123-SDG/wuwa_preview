'use strict';
// Evaluate the same alignment code inserted into the standalone page.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const engine = fs.readFileSync(path.join(__dirname, '../site/static/align.js'), 'utf8');
const assembleIndex = vm.runInNewContext(engine + '\nassembleIndex');

function readIndex(folder) {
    const versions = fs.readdirSync(folder).filter(name => /^3[.][0-8]$/.test(name)).sort();
    return Object.fromEntries(versions.map(version => {
        const load = name => JSON.parse(fs.readFileSync(path.join(folder, version, name + '.json'), 'utf8'));
        return [version, {edition: load('edition'), digest: load('digest')}];
    }));
}

function distances(digest) {
    return digest.summary.map(row => {
        const chapter = digest.chapters[row.chapter - 1];
        const intervals = row.sentences.filter(s => s.t >= chapter.start && s.t < chapter.end);
        if (!intervals.length) return null;
        return Math.min(...intervals.map(s => Math.max(0, s.t - row.pic, row.pic - s.end)));
    });
}

function measure(v, original, {edition, digest}) {
    const {name, bv, hero, highlights, alignment} = edition;
    const choices = ['prior', 'second'];
    const exact = key => alignment.filter(h => h.proof.includes(h[key])).length;
    const inside = key => alignment.filter(h =>
        h.support.some(([start, end]) => start <= h[key] && h[key] <= end)
    ).length;
    return {
        v, name, bv, hero,
        highlights: highlights.map(h => [h.title, h.second]),
        d0: distances(original.digest),
        d1: distances(digest),
        timestamp: choices.map(exact),
        span: choices.map(inside),
        n: digest.chapters.length,
        summary: digest.summary.length,
        sentences: digest.summary.reduce((n, row) => n + row.sentences.length, 0),
        frames: digest.chapters.reduce((n, chapter) => n + chapter.frames.length, 0),
        facts: digest.chapters.reduce((n, chapter) => n + chapter.facts.length, 0)
    };
}

const items = readIndex(process.argv[2]);
const display = assembleIndex(items);
const metrics = Object.entries(display).map(([v, record]) => measure(v, items[v], record));
console.log(JSON.stringify(metrics));
