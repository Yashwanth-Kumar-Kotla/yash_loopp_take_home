-- Demo personas (Global Constraints table). Dates are relative to now() so demos stay valid.
INSERT INTO customers (id, email, name, tier, contract_status, contract_end, verification_pin, account_fields) VALUES
 ('CUS-001', 'free.fiona@example.com',       'Fiona Free',   'free',       'active',    (now() + interval '300 days')::date, '1111', '{"phone":"+1-555-0101","notification_pref":"email"}'),
 ('CUS-002', 'pro.priya@example.com',        'Priya Patel',  'pro',        'active',    (now() + interval '200 days')::date, '2222', '{"phone":"+1-555-0102","notification_pref":"email"}'),
 ('CUS-003', 'ent.eli@example.com',          'Eli Enterprise','enterprise','active',    (now() + interval '400 days')::date, '3333', '{"phone":"+1-555-0103","notification_pref":"sms"}'),
 ('CUS-004', 'pro.expired.omar@example.com', 'Omar Ortiz',   'pro',        'expired',   (now() - interval '20 days')::date,  '4444', '{"phone":"+1-555-0104","notification_pref":"email"}'),
 ('CUS-005', 'suspended.sam@example.com',    'Sam Suspended','pro',        'suspended', (now() + interval '100 days')::date, '5555', '{"phone":"+1-555-0105","notification_pref":"email"}');

INSERT INTO orders (id, customer_id, product, amount_cents, purchased_at) VALUES
 ('ORD-1182', 'CUS-002', 'Pro plan - monthly',           7900,  now() - interval '10 days'),
 ('ORD-1101', 'CUS-002', 'Pro plan - monthly',           7900,  now() - interval '40 days'),
 ('ORD-2210', 'CUS-003', 'Enterprise seats add-on (10)', 45000, now() - interval '15 days'),
 ('ORD-2150', 'CUS-003', 'Enterprise plan - monthly',    99000, now() - interval '25 days'),
 ('ORD-4401', 'CUS-004', 'Pro plan - monthly',           7900,  now() - interval '5 days'),
 ('ORD-5501', 'CUS-005', 'Pro plan - monthly',           7900,  now() - interval '3 days');
