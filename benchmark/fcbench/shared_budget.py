from __future__ import annotations
from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
from .budget import BudgetStop, _money
_LOCK = threading.Lock()

class SharedBudget:

    def __init__(self, path, limit):
        self.path = Path(path)
        self.limit = _money(limit)
        if not 0 < self.limit <= 220:
            raise ValueError('shared API budget must be positive and at most 220 USD')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.state():
            pass

    @contextmanager
    def state(self):
        with _LOCK, self.path.with_suffix('.lock').open('a+b') as lock:
            if os.name == 'nt':
                import msvcrt
                lock.seek(0)
                lock.write(b'\x00')
                lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                data = json.loads(self.path.read_text()) if self.path.exists() else {'limit': self.limit, 'owners': {}, 'stopped': None}
                if self.limit > data['limit']:
                    raise ValueError('refusing to raise the shared API budget')
                data['limit'] = self.limit
                yield data
                temporary = self.path.with_suffix('.tmp')
                with temporary.open('w', encoding='utf-8') as stream:
                    json.dump(data, stream, allow_nan=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self.path)
                if os.name != 'nt':
                    descriptor = os.open(self.path.parent, os.O_RDONLY)
                    try:
                        os.fsync(descriptor)
                    finally:
                        os.close(descriptor)
            finally:
                if os.name == 'nt':
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def sync(self, owner, spent, pending):
        with self.state() as data:
            previous = data['owners'].get(owner)
            if previous:
                orphaned = sum((v for t, v in previous['pending'].items() if t not in pending))
                spent = max(spent, previous['spent'] + orphaned)
            data['owners'][owner] = {'spent': _money(spent), 'pending': {t: _money(p['ceiling_usd']) for t, p in pending.items()}}

    def reserve(self, owner, ticket, amount):
        with self.state() as data:
            if data['stopped']:
                raise BudgetStop(data['stopped'])
            spent = sum((v['spent'] for v in data['owners'].values()))
            held = sum((sum(v['pending'].values()) for v in data['owners'].values()))
            if spent + amount > data['limit'] + 1e-09:
                raise BudgetStop('shared API budget cannot cover the next request')
            if spent + held + amount > data['limit'] + 1e-09:
                return False
            data['owners'][owner]['pending'][ticket] = amount
            return True

    def settle(self, owner, ticket, amount):
        with self.state() as data:
            account = data['owners'][owner]
            ceiling = account['pending'].pop(ticket)
            account['spent'] += amount
            if amount > ceiling + 1e-09:
                data['stopped'] = 'request exceeded quoted reserve; review pricing'
