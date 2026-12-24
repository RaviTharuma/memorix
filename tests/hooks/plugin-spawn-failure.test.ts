import { EventEmitter } from 'node:events';
import { PassThrough } from 'node:stream';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

// Pi and OMP load these extensions into their own process. A hook that cannot
// start must never take the host down: macOS throws ENOEXEC synchronously from
// spawn() for a `memorix-hook` without an interpreter line (Memorix 1.11.1 to
// 2.0.x), and E2BIG or an invalid env value throws synchronously everywhere.

const spawnMock = vi.hoisted(() => vi.fn());
vi.mock('node:child_process', () => ({ spawn: spawnMock }));

function syncSpawnError(code: string): Error {
  return Object.assign(new Error(`spawn ${code}`), { code });
}

function childThatPrints(stdout: string) {
  const child = new EventEmitter() as EventEmitter & {
    stdout: PassThrough;
    stderr: PassThrough;
    stdin: PassThrough;
    kill: () => void;
  };
  child.stdout = new PassThrough();
  child.stderr = new PassThrough();
  child.stdin = new PassThrough();
  child.kill = () => {};
  setImmediate(() => {
    child.stdout.end(stdout);
    child.stderr.end();
    setImmediate(() => child.emit('close', 0));
  });
  return child;
}

type Handler = (event: unknown, ctx: unknown) => unknown;

async function loadExtension(relPath: string) {
  vi.resetModules();
  const mod = await import(relPath);
  const handlers = new Map<string, Handler>();
  mod.default({
    on: (name: string, handler: Handler) => handlers.set(name, handler),
    registerCommand: () => {},
  });
  return handlers;
}

const extensions = [
  { name: 'pi', path: '../../plugins/pi/memorix/extensions/memorix.js' },
  { name: 'omp', path: '../../plugins/omp/memorix/extensions/memorix.js' },
];

describe.each(extensions)('$name extension when spawn() throws synchronously', ({ name, path }) => {
  const ctx = { cwd: '/tmp/project' };
  const unhandled: unknown[] = [];
  const onUnhandled = (reason: unknown) => unhandled.push(reason);

  beforeEach(() => {
    spawnMock.mockReset();
    unhandled.length = 0;
    process.on('unhandledRejection', onUnhandled);
    vi.spyOn(console, 'error').mockImplementation(() => {});
  });

  afterEach(() => {
    process.off('unhandledRejection', onUnhandled);
    vi.restoreAllMocks();
  });

  it('falls back to `memorix hook` when memorix-hook cannot be executed (ENOEXEC)', async () => {
    spawnMock.mockImplementation((command: string) => {
      if (command.startsWith('memorix-hook')) throw syncSpawnError('ENOEXEC');
      return childThatPrints(JSON.stringify({ systemMessage: 'remembered context' }));
    });
    const handlers = await loadExtension(path);

    await handlers.get('session_start')!({ reason: 'startup' }, ctx);
    const injected = await handlers.get('before_agent_start')!({ prompt: 'hi' }, ctx);

    expect(spawnMock.mock.calls.map(([command, args]) => [command, args[0]])).toContainEqual([
      'memorix',
      'hook',
    ]);
    expect(injected).toMatchObject({ message: { content: expect.stringContaining('remembered context') } });
  });

  it('keeps the host alive after an answer when no hook command can start', async () => {
    spawnMock.mockImplementation(() => {
      throw syncSpawnError('E2BIG');
    });
    const handlers = await loadExtension(path);

    await expect(handlers.get('session_start')!({ reason: 'startup' }, ctx)).resolves.toBeUndefined();
    handlers.get('tool_result')!({ toolName: 'bash', input: {}, content: [], isError: false }, ctx);
    handlers.get('agent_end')!({ messages: [{ role: 'assistant', content: 'done' }] }, ctx);
    await new Promise((resolve) => setTimeout(resolve, 20));

    expect(unhandled, `${name} leaked a rejection`).toEqual([]);
    expect(spawnMock).toHaveBeenCalled();
  });
});
