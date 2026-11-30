"""SQLite rater store with invite authentication and no aggregate queries in the UI."""
from pathlib import Path
from contextlib import contextmanager
import hashlib
import hmac
import json
import random
import secrets
import sqlite3
from .common import now, digest
from .rubric import validate_scores


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS raters(code TEXT PRIMARY KEY, token_hash TEXT NOT NULL,
              profile TEXT, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS assignments(code TEXT, dataset TEXT, plan_id TEXT, position INTEGER,
              PRIMARY KEY(code,dataset,plan_id));
            CREATE TABLE IF NOT EXISTS ratings(code TEXT, dataset TEXT, mode TEXT, plan_id TEXT,
              rubric_hash TEXT, scores TEXT, submitted INTEGER, updated_at TEXT,
              PRIMARY KEY(code,dataset,plan_id));
            CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT);
            ''')

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.row_factory = sqlite3.Row
            with db:
                yield db
        finally:
            db.close()

    def invite(self, code):
        token = secrets.token_urlsafe(24)
        with self.db() as db:
            db.execute('INSERT INTO raters VALUES(?,?,NULL,?)',
                       (code, hashlib.sha256(token.encode()).hexdigest(), now()))
        return token

    def authenticate(self, code, token):
        with self.db() as db:
            r = db.execute('SELECT token_hash FROM raters WHERE code=?', (code,)).fetchone()
        return bool(r and hmac.compare_digest(r['token_hash'], hashlib.sha256(token.encode()).hexdigest()))

    def profile(self, code, value=None):
        with self.db() as db:
            if value is not None:
                db.execute('UPDATE raters SET profile=? WHERE code=? AND profile IS NULL',
                           (json.dumps(value), code))
            r = db.execute('SELECT profile FROM raters WHERE code=?', (code,)).fetchone()
        return json.loads(r['profile']) if r and r['profile'] else None

    def order(self, code, package):
        dataset = digest(package)
        ids = [x['plan_id'] for x in package['items']]
        with self.db() as db:
            found = db.execute('SELECT plan_id FROM assignments WHERE code=? AND dataset=? ORDER BY position',
                               (code, dataset)).fetchall()
            if not found:
                random.SystemRandom().shuffle(ids)
                db.executemany('INSERT INTO assignments VALUES(?,?,?,?)',
                               [(code, dataset, x, i) for i, x in enumerate(ids)])
                return ids
        return [x['plan_id'] for x in found]

    def save(self, code, package, plan_id, rubric, scores, submitted=False):
        if plan_id not in {p['plan_id'] for p in package['items']}:
            raise ValueError('Plan is not assigned')
        if package['mode'] == 'definitive':
            with self.db() as db:
                frozen = db.execute("SELECT value FROM metadata WHERE key='frozen_rubric'").fetchone()
            if not frozen or frozen['value'] != rubric['sha256']:
                raise ValueError('Freeze the calibrated rubric before definitive evaluation')
        if submitted:
            validate_scores(scores)
        dataset = digest(package)
        with self.db() as db:
            existing = db.execute('SELECT submitted FROM ratings WHERE code=? AND dataset=? AND plan_id=?',
                                  (code, dataset, plan_id)).fetchone()
            if existing and existing['submitted']:
                raise ValueError('Submitted assessments are immutable; adjudicate in a separate record')
            db.execute('INSERT OR REPLACE INTO ratings VALUES(?,?,?,?,?,?,?,?)',
                       (code, dataset, package['mode'], plan_id, rubric['sha256'], json.dumps(scores),
                        int(submitted), now()))

    def mine(self, code, package):
        with self.db() as db:
            return {x['plan_id']: dict(x) for x in db.execute(
                'SELECT plan_id,scores,submitted FROM ratings WHERE code=? AND dataset=?',
                (code, digest(package)))}

    def freeze(self, rubric):
        with self.db() as db:
            old = db.execute("SELECT value FROM metadata WHERE key='frozen_rubric'").fetchone()
            if old and old['value'] != rubric['sha256']:
                raise ValueError('Use a new study/database for a different frozen instrument')
            db.execute("INSERT OR IGNORE INTO metadata VALUES('frozen_rubric',?)", (rubric['sha256'],))

    def export(self, directory):
        import pandas as pd
        rows = []
        with self.db() as db:
            raw = db.execute('SELECT * FROM ratings WHERE submitted=1').fetchall()
            profiles = [dict(x) for x in db.execute('SELECT code,profile,created_at FROM raters')]
        for r in raw:
            base = {k: r[k] for k in ('code', 'dataset', 'mode', 'plan_id', 'rubric_hash', 'updated_at')}
            scores = json.loads(r['scores'])
            for dimension in ('procedural', 'quality', 'screening'):
                for criterion, score in scores[dimension].items():
                    rows.append({**base, 'dimension': dimension, 'criterion': criterion,
                                 'score': score, 'observations': scores['observations']})
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(directory / 'ratings.csv', index=False)
        with pd.ExcelWriter(directory / 'ratings.xlsx', engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Independent ratings', index=False)
            pd.DataFrame(profiles).to_excel(writer, sheet_name='Rater profiles', index=False)
        return len(raw)
