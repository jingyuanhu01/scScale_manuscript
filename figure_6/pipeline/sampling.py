import torch


class NewBatchSampler:
    def __init__(self):
        self.reset(torch.empty(0, dtype=torch.long))

    def reset(self, rows):
        self.rows = torch.as_tensor(rows, dtype=torch.long).clone()
        self.order = torch.empty(0, dtype=torch.long)
        self.cursor = 0
        self.exposure = torch.zeros(len(self.rows), dtype=torch.long)

    def draw(self, n, generator):
        assert len(self.rows) > 0
        pieces = []
        while n:
            if self.cursor == len(self.order):
                self.order = torch.randperm(len(self.rows), generator=generator)
                self.cursor = 0
            k = min(n, len(self.order) - self.cursor)
            ix = self.order[self.cursor : self.cursor + k]
            self.exposure.index_add_(0, ix, torch.ones(k, dtype=torch.long))
            pieces.append(self.rows[ix])
            self.cursor += k
            n -= k
        return torch.cat(pieces)

    def state_dict(self):
        return dict(
            rows=self.rows.clone(),
            order=self.order.clone(),
            cursor=self.cursor,
            exposure=self.exposure.clone(),
        )

    def load_state_dict(self, s):
        self.rows = s["rows"].clone()
        self.order = s["order"].clone()
        self.cursor = s["cursor"]
        self.exposure = s["exposure"].clone()


import torch


class StateNewBatchSampler:
    def __init__(self):
        self.reset(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))

    def reset(self, rows, labels):
        self.rows = torch.as_tensor(rows, dtype=torch.long).clone()
        self.labels = torch.as_tensor(labels, dtype=torch.long).clone()
        assert len(self.rows) == len(self.labels)
        self.chunks = torch.empty((0, 128), dtype=torch.long)
        self.cursor = 0
        self.exposure = torch.zeros(len(self.rows), dtype=torch.long)

    def draw_set(self, generator):
        if self.cursor == len(self.chunks):
            chunks = []
            for label in torch.unique(self.labels):
                ix = torch.where(self.labels == label)[0]
                ix = ix[torch.randperm(len(ix), generator=generator)]
                for start in range(0, len(ix), 128):
                    part = ix[start : start + 128]
                    if len(part) < 128:
                        part = torch.cat(
                            [
                                part,
                                ix[
                                    torch.randint(
                                        len(ix), (128 - len(part),), generator=generator
                                    )
                                ],
                            ]
                        )
                    chunks.append(part)
            self.chunks = torch.stack(chunks)
            self.chunks = self.chunks[
                torch.randperm(len(self.chunks), generator=generator)
            ]
            self.cursor = 0
        ix = self.chunks[self.cursor]
        self.cursor += 1
        assert torch.unique(self.labels[ix]).numel() == 1
        self.exposure.index_add_(0, ix, torch.ones(128, dtype=torch.long))
        return int(self.labels[ix[0]]), self.rows[ix]

    def state_dict(self):
        return dict(
            rows=self.rows.clone(),
            labels=self.labels.clone(),
            chunks=self.chunks.clone(),
            cursor=self.cursor,
            exposure=self.exposure.clone(),
        )

    def load_state_dict(self, s):
        for k, v in s.items():
            setattr(self, k, v.clone() if torch.is_tensor(v) else v)
