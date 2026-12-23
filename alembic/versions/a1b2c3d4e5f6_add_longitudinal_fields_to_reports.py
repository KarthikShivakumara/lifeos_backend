"""Add longitudinal fields to reports table
 
Revision ID: a1b2c3d4e5f6
Revises: 92ff04c076a1
Create Date: 2026-09-21 22:55:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a1b2c3d4e5f6'
down_revision: Union[str, Sequence[str], None] = '92ff04c076a1'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("reports") as batch_op:
        batch_op.add_column(sa.Column("period_key", sa.String(32), nullable=True))
        batch_op.add_column(sa.Column("period_start", sa.String(16), nullable=True))
        batch_op.add_column(sa.Column("period_end", sa.String(16), nullable=True))
        batch_op.add_column(sa.Column("summary_text", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("data_json", sa.Text(), nullable=True))
        batch_op.alter_column("summary", existing_type=sa.Text(), nullable=True)
        batch_op.create_index("idx_reports_user_type_period", ["user_id", "report_type", "period_key"])
        batch_op.create_unique_constraint("uq_reports_user_type_period", ["user_id", "report_type", "period_key"])


def downgrade() -> None:
    with op.batch_alter_table("reports") as batch_op:
        batch_op.drop_constraint("uq_reports_user_type_period", type_="unique")
        batch_op.drop_index("idx_reports_user_type_period")
        batch_op.drop_column("data_json")
        batch_op.drop_column("summary_text")
        batch_op.drop_column("period_end")
        batch_op.drop_column("period_start")
        batch_op.drop_column("period_key")
        batch_op.alter_column("summary", existing_type=sa.Text(), nullable=False)
