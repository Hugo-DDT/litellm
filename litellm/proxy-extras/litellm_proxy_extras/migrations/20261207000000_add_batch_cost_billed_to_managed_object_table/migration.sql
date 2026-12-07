-- batch_processed means the poller is finished with the row, billed or not.
-- batch_cost_billed is set only when CheckBatchCost has written the spend row.
SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_ManagedObjectTable" ADD COLUMN IF NOT EXISTS "batch_cost_billed" BOOLEAN NOT NULL DEFAULT false;
