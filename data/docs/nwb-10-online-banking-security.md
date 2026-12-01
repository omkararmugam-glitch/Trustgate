# Northwind Bank: Online Banking, Limits and Security

*Fictional institution. Invented limits for testing only.*

Doc ID: NWB-10

## Transfer and deposit limits

| Service | Daily limit | Monthly or rolling limit |
|---|---|---|
| NorthPay person-to-person transfers | $2,500 per day | $10,000 per calendar month |
| Transfers between your own Northwind accounts | No limit | No limit |
| External transfers to other banks | $5,000 per day | $25,000 per calendar month |
| Mobile check deposit | $5,000 per day | $20,000 per rolling 30 days |

Customers whose accounts have been open for less than 90 days have mobile check deposit limits of $1,000 per day.

## Funds availability for mobile check deposits

Deposits made before 21:00 on a business day are processed that day. The first $225 is available the next business day; the remainder is available within 2 business days. Northwind may hold funds longer for deposits above $5,525 or for new accounts, and will notify the customer if it does.

## Security features

- Two-factor authentication (2FA) is required for every new device.
- Online banking sessions time out after 10 minutes of inactivity.
- The account is locked after 5 failed login attempts in a row. It can be unlocked by resetting the password with 2FA or by calling customer service.
- Customers receive alerts for logins from new devices and for transfers over $1,000.

## What Northwind will never ask for

Northwind will never ask customers, by phone, email, text or chat, to share their password, their full card PIN, or a one-time passcode (OTP). Northwind will never ask customers to move money to a "safe account". Anyone asking for these is a fraudster, and the customer should end the contact and call the number on the back of their card.

## Reporting fraud

Suspected fraud should be reported immediately by calling the 24/7 fraud line or by using "Report fraud" in the mobile app.
