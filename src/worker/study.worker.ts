/// <reference lib="webworker" />
import { makeDataset, studySeed, type DatasetId, type InitKind, type SeedStudy } from '../sim';

export type StudyRequest =
  | {
      type: 'run';
      id: number;
      dataset: DatasetId;
      n: number;
      k: number;
      epochs: number;
      init: InitKind;
      revival: boolean;
      seeds: number;
    }
  | { type: 'cancel' };

export interface StudyReply {
  id: number;
  studies: SeedStudy[];
  done: boolean;
}

let active = 0;
const pause = () => new Promise<void>((resolve) => setTimeout(resolve, 0));
const send = (reply: StudyReply) => (self as DedicatedWorkerGlobalScope).postMessage(reply);

async function run(request: Extract<StudyRequest, { type: 'run' }>): Promise<void> {
  const data = makeDataset(request.dataset, request.n);
  let batch: SeedStudy[] = [];
  let sent = performance.now();
  // Seeds 1, 2, 3, …: the same ones every time, so the panel shows the same numbers again.
  for (let seed = 1; seed <= request.seeds && active === request.id; seed++) {
    batch.push(
      studySeed({
        points: data.points,
        n: data.n,
        k: request.k,
        epochs: request.epochs,
        init: request.init,
        revival: request.revival,
        seed,
      }),
    );
    if (performance.now() - sent > 80 || seed === request.seeds) {
      send({ id: request.id, studies: batch, done: seed === request.seeds });
      batch = [];
      sent = performance.now();
      // Lets a cancel message through between seeds.
      await pause();
    }
  }
}

self.addEventListener('message', (event: MessageEvent<StudyRequest>) => {
  const request = event.data;
  if (request.type === 'cancel') {
    active = 0;
  } else {
    active = request.id;
    void run(request);
  }
});
