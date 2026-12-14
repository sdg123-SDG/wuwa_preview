// Synthetic chapter: verify evidence can change a picture without modifying predictions.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const js = fs.readFileSync(path.join(__dirname, '../site/static/align.js'), 'utf8');
const select = vm.runInNewContext(js + '\nselectWithinChapter');
const fact = {name:'夏日活动', span:[30,35], t:31, support:4, score:.98};
const record = {
  edition:{crop:{}, hero:[1,2,3], highlights:[{id:1, title:fact.name, second:10}]},
  digest:{chapters:[{id:1,topic:'版本活动',frames:[10,31],facts:[fact]}]}
};
assert.equal(select(record).highlights[0].second,31);
assert.equal(record.edition.highlights[0].second,10);
record.edition.hero = [1,2,31];
assert.equal(select(record).highlights[0].second,10);
record.edition.hero = [1,2,3];
fact.support = 1;
assert.equal(select(record).highlights[0].second,10);
console.log('Highlight alignment passed');
